"""R1 unit & integration tests: canonical taxonomy, zero silent fallback, engine activation, V100, multi-GPU, and benchmarks."""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cosmicvllm import __main__ as cli_main
from cosmicvllm import benchmarks, calculator, parallel, runtimes, system_ops, volta_install
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters

FORBIDDEN_THIRD_PARTY = (
    "strata",
    "freetoken",
    "ktransformers",
    "llama.cpp",
    "vllm",
    "mlx",
    "ninfer",
    "volta forever",
)


def _assert_no_third_party(blob: str, *, allow: tuple[str, ...] = ()) -> None:
    low = blob.lower()
    for term in FORBIDDEN_THIRD_PARTY:
        if term in allow:
            continue
        assert term not in low, f"Leaked third-party name {term!r} in customer-facing text: {blob}"


# ---------------------------------------------------------------------------
# 1. Frozen Canonical Mode & Tier Taxonomy + Strict De-Branding
# ---------------------------------------------------------------------------


def test_frozen_canonical_taxonomy_and_legacy_aliases(tmp_path, monkeypatch):
    assert adapters.PUBLIC_ENGINE_LABELS == {
        "cosmic_turbo": "速度模式",
        "cosmic_compress": "适中模式",
        "cosmic_universe": "压缩模式",
        "cosmic_hyper": "极致模式",
        "standard": "兼容模式",
        "vllm": "并发模式",
    }
    assert adapters.CUSTOMER_ENGINE_DISPLAY_NAMES == {
        "cosmic_turbo": "Cosmic 极速引擎",
        "cosmic_compress": "Cosmic 均衡引擎",
        "cosmic_universe": "Cosmic 压缩引擎",
        "cosmic_hyper": "Cosmic 专核引擎",
        "standard": "Cosmic 原生推理核",
        "vllm": "Cosmic 并发推理核",
    }

    # Legacy alias normalization in adapters & calculator
    assert adapters.to_public_engine_id("极速模式") == "cosmic_turbo"
    assert adapters.to_public_engine_id("超极速模式") == "cosmic_turbo"
    assert adapters.to_public_engine_id("中档模式") == "cosmic_compress"
    assert adapters.to_public_engine_id("极致模式") == "cosmic_hyper"
    assert adapters.to_public_engine_id("超级压缩模式") == "cosmic_universe"

    assert adapters.normalize_mode("极速模式") == "max_speed"
    assert adapters.normalize_mode("超极速模式") == "max_speed"
    assert adapters.normalize_mode("中档模式") == "balanced"
    assert adapters.normalize_mode("超级压缩模式") == "memory_tier"
    assert adapters.normalize_mode("极致模式") == "hyper_speed"

    assert calculator.normalize_inference_mode("超极速模式") == "cosmic_turbo"
    assert calculator.normalize_inference_mode("极速模式") == "cosmic_turbo"
    assert calculator.normalize_inference_mode("中档模式") == "cosmic_compress"
    assert calculator.normalize_inference_mode("超级压缩模式") == "cosmic_universe"
    assert calculator.normalize_inference_mode("极致模式") == "cosmic_hyper"

    # Zero third-party identifiers in customer-facing outputs
    for ed in ("linux", "windows", "macos"):
        for mode_item in adapters.get_performance_modes(ed):
            for field in ("name", "engine_display_name", "en_name", "target_tps", "tagline"):
                if mode_item.get(field):
                    _assert_no_third_party(str(mode_item[field]))

        cfg = CosmicConfig()
        fake = tmp_path / f"bin-{ed}"
        fake.write_text("#!/bin/sh\n")
        monkeypatch.setattr(cfg, "resolved_binaries", lambda f=str(fake): {
            "freetoken": f, "strata": f, "kt": f, "vllm_python": f,
            "llamacpp": f, "cosmic_mlx": f, "cosmic_hyper": f, "volta_vf": f,
        })
        monkeypatch.setattr(adapters, "gguf_core_ready", lambda p: True)
        monkeypatch.setattr(adapters, "dedicated_ready", lambda p: True)
        monkeypatch.setattr(adapters, "kt_server_ready", lambda p: True)
        monkeypatch.setattr(adapters, "turbo_compiler_missing", lambda p: False)
        engines = adapters.detect_all_engines(cfg, edition=ed)
        for eng in engines:
            for field in ("name", "display_name", "role", "description", "status_label", "binary", "version"):
                if eng.get(field):
                    _assert_no_third_party(str(eng[field]))

    calc_res = calculator.estimate_hardware_performance(gpu_model="a100_40g", gpu_count=2, edition="linux", inference_mode="超级压缩模式")
    assert calc_res["inputs"]["inference_mode"] == "cosmic_universe"
    for m_item in calc_res["catalog"]["modes"]:
        for field in ("label", "short", "display_name", "note"):
            _assert_no_third_party(str(m_item.get(field) or ""))
    _assert_no_third_party(json.dumps(calc_res["summary"], ensure_ascii=False))
    for row in calc_res["models"]:
        _assert_no_third_party(f"{row['mode_label']} {row['tier_label']} {row['storage_note']}")

    for rid, (label, _, _) in system_ops._MANAGED_RUNTIME_MAP.items():
        _assert_no_third_party(label)


# ---------------------------------------------------------------------------
# 2. Zero Silent Fallback & Explicit Activation Telemetry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("explicit_engine", [
    "cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm", "cosmic_hyper",
])
def test_explicit_engine_never_falls_back_to_standard(tmp_path, monkeypatch, explicit_engine):
    monkeypatch.setenv("COSMICVLLM_EDITION", "linux")
    llama = tmp_path / "llama-server"
    llama.write_text("#!/bin/sh\n")
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "freetoken": None, "strata": None, "kt": None, "vllm_python": None,
        "llamacpp": str(llama), "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    })
    monkeypatch.setattr(adapters, "gguf_core_ready", lambda p: True)
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})
    model = {
        "id": "m1", "name": "Qwen3-8B-Q4_K_M", "format": "gguf", "path": str(tmp_path / "m.gguf"),
        "host_cards": [{"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000}],
        "host_vram_gib": 40.0, "host_free_vram_gib": 38.0, "host_gpu_available": True,
    }
    with pytest.raises(adapters.EngineActivationError) as exc_info:
        adapters.resolve_launch_spec(model, cfg, 18080, engine_override=explicit_engine)
    assert isinstance(exc_info.value, RuntimeError)
    assert exc_info.value.remediation in ("install_engine", "select_safetensors", "check_model_format")
    _assert_no_third_party(str(exc_info.value))


def test_auto_step_down_records_telemetry(tmp_path, monkeypatch):
    monkeypatch.setenv("COSMICVLLM_EDITION", "linux")
    llama = tmp_path / "llama-server"
    llama.write_text("#!/bin/sh\n")
    gguf = tmp_path / "dense.gguf"
    gguf.write_bytes(b"GGUF")
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "freetoken": None, "strata": None, "kt": None, "vllm_python": None,
        "llamacpp": str(llama), "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    })
    monkeypatch.setattr(adapters, "gguf_core_ready", lambda p: True)
    monkeypatch.setattr(adapters, "probe_llama_server_caps", lambda p: {"--flash-attn"})
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})
    model = {
        "id": "dense", "name": "Qwen2.5-7B-Q4_K_M", "format": "gguf", "path": str(gguf),
        "is_moe": False, "size_gib": 4.5,
        "host_cards": [{"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000}],
        "host_vram_gib": 40.0, "host_free_vram_gib": 38.0, "host_gpu_available": True,
    }
    spec = adapters.resolve_launch_spec(model, cfg, 18088, engine_override="auto")
    assert spec.requested_engine == "auto"
    assert spec.resolved_engine_id == "standard"
    assert spec.internal_driver == "native_cuda_core"
    assert spec.accelerated is False
    assert spec.fallback_reason
    assert spec.resolved_options["requested_engine"] == "auto"
    assert spec.resolved_options["resolved_engine_id"] == "standard"
    assert spec.resolved_options["accelerated"] is False
    assert spec.resolved_options["internal_driver"] == "native_cuda_core"
    _assert_no_third_party(spec.fallback_reason)
    _assert_no_third_party(spec.resolved_options["actual_backend"])


# ---------------------------------------------------------------------------
# 3. FreeToken (cosmic_turbo): nvcc, headers, LD_LIBRARY_PATH, TP=2, GGUF
# ---------------------------------------------------------------------------


def test_freetoken_safetensors_tp2_headers_and_nvidia_libs(tmp_path, monkeypatch):
    venv = tmp_path / "turbo" / "current"
    ft_bin = venv / "bin" / "ft"
    ft_bin.parent.mkdir(parents=True)
    ft_bin.write_text("#!/bin/sh\n")
    cu13 = venv / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13"
    (cu13 / "bin").mkdir(parents=True)
    (cu13 / "bin" / "nvcc").write_text("#!/bin/sh\n")
    (cu13 / "lib").mkdir(parents=True)
    nccl_lib = venv / "lib" / "python3.12" / "site-packages" / "nvidia" / "nccl" / "lib"
    nccl_lib.mkdir(parents=True)

    inc_dir = tmp_path / "include" / f"python{os.sys.version_info.major}.{os.sys.version_info.minor}"
    inc_dir.mkdir(parents=True)
    (inc_dir / "Python.h").write_text("/* Python.h */")
    (inc_dir / "pyconfig.h").write_text("/* pyconfig.h */")

    monkeypatch.setattr(runtimes, "IS_WINDOWS", False)
    monkeypatch.setattr(runtimes, "IS_MACOS", False)
    monkeypatch.setattr(runtimes.sys, "base_prefix", str(tmp_path))
    monkeypatch.setattr(adapters, "resolve_edition", lambda e=None: "linux")
    monkeypatch.setattr(adapters, "dedicated_ready", lambda p: True)
    monkeypatch.setattr(adapters, "turbo_compiler_missing", lambda p: False)
    monkeypatch.setattr(adapters, "supports_parallel_switch", lambda *a, **kw: True)
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})

    ok_hdr, dirs = runtimes.verify_turbo_python_headers(str(ft_bin))
    assert ok_hdr and str(inc_dir) in dirs

    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "freetoken": str(ft_bin), "strata": None, "kt": None, "vllm_python": None,
        "llamacpp": None, "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    })
    st_dir = tmp_path / "Qwen3-30B-A3B-FP8"
    st_dir.mkdir()
    model = {
        "id": "qwen3-fp8", "name": "Qwen3-30B-A3B-FP8", "format": "fp8", "path": str(st_dir),
        "is_moe": True, "size_gib": 32.0, "explicit_gpu_ids": "0,1",
        "host_cards": [
            {"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39500, "gpu_uuid": "GPU-aaa"},
            {"index": 1, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39500, "gpu_uuid": "GPU-bbb"},
        ],
        "host_vram_gib": 80.0, "host_free_vram_gib": 77.0, "host_gpu_available": True,
    }
    spec = adapters.resolve_launch_spec(model, cfg, 18090, engine_override="cosmic_turbo")
    assert spec.command[spec.command.index("--tensor-parallel-size") + 1] == "2"
    assert str(cu13 / "lib") in spec.env.get("LD_LIBRARY_PATH", "")
    assert str(nccl_lib) in spec.env.get("LD_LIBRARY_PATH", "")
    assert str(inc_dir) in spec.env.get("CPATH", "")
    assert spec.accelerated is True


def test_freetoken_gguf_non_shardable_routes_auto_or_errors_when_too_large(tmp_path, monkeypatch):
    ft_bin = tmp_path / "ft"
    st_bin = tmp_path / "strata.py"
    for p in (ft_bin, st_bin):
        p.write_text("#!/bin/sh\n")
    monkeypatch.setattr(adapters, "resolve_edition", lambda e=None: "linux")
    monkeypatch.setattr(adapters, "dedicated_ready", lambda p: True)
    monkeypatch.setattr(adapters, "turbo_compiler_missing", lambda p: False)
    monkeypatch.setattr(adapters, "supports_parallel_switch", lambda *a, **kw: True)
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "freetoken": str(ft_bin), "strata": str(st_bin), "kt": None, "vllm_python": None,
        "llamacpp": None, "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    })

    oversized_qwen4 = {
        "id": "q4-big", "name": "Qwen4-35B-A3B-UD-Q8_K_XL", "architecture": "qwen4exp",
        "format": "gguf", "is_moe": True, "size_gib": 45.0, "path": str(tmp_path / "q4.gguf"),
        "explicit_gpu_ids": "0,1",
        "host_cards": [
            {"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000, "gpu_uuid": "GPU-aaa"},
            {"index": 1, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000, "gpu_uuid": "GPU-bbb"},
        ],
        "host_vram_gib": 80.0, "host_free_vram_gib": 76.0, "host_gpu_available": True,
    }
    # Auto cleanly routes to cosmic_compress instead of crashing FreeToken
    auto_spec = adapters.resolve_launch_spec(oversized_qwen4, cfg, 18091, mode="max_speed", engine_override="auto")
    assert auto_spec.engine_id == "cosmic_compress"
    # Explicit cosmic_turbo fails with structured remediation when single card cannot fit it
    with pytest.raises(adapters.EngineActivationError) as exc_info:
        adapters.resolve_launch_spec(oversized_qwen4, cfg, 18091, engine_override="cosmic_turbo")
    assert exc_info.value.remediation == "switch_single_gpu"


# ---------------------------------------------------------------------------
# 4. Strata (cosmic_compress): offline staging, 5s timeout, 3s preflight
# ---------------------------------------------------------------------------


def test_strata_shape_engine_offline_dir_and_5s_timeout(tmp_path, monkeypatch):
    comp_root = tmp_path / "compress"
    st_bin = comp_root / "control" / "strata.py"
    st_bin.parent.mkdir(parents=True)
    st_bin.write_text("# strata\n")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in [("engine-component.json", b'{"id":"strata-q4-lite"}'), ("strata", b"\x7fELFmock")]:
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    archive_bytes = buf.getvalue()
    sha = hashlib.sha256(archive_bytes).hexdigest()

    offline = tmp_path / "offline"
    offline.mkdir()
    (offline / "mock-q4-lite.tar.gz").write_bytes(archive_bytes)

    monkeypatch.setattr(runtimes, "IS_WINDOWS", False)
    monkeypatch.setattr(runtimes, "IS_MACOS", False)
    monkeypatch.setattr(runtimes.platform, "machine", lambda: "x86_64")
    monkeypatch.setitem(runtimes._STRATA_ARCHIVES["linux"], "q4_lite", ("mock-q4-lite.tar.gz", len(archive_bytes), sha))
    # Simulate tight host disk (< 2 GiB) that still easily fits the small archive
    monkeypatch.setattr(runtimes.shutil, "disk_usage", lambda p: SimpleNamespace(free=700 * 1024**2))
    monkeypatch.setenv("COSMIC_RUNTIME_ARCHIVE_DIR", str(offline))
    monkeypatch.setattr(runtimes, "_download_stream", lambda *a, **kw: pytest.fail("Should use offline archive first"))

    assert runtimes.ensure_strata_shape_engine(str(st_bin), "q4_lite") is True
    extracted = comp_root / "components" / "shapes" / "q4_lite" / "engine" / f"{runtimes._STRATA_RELEASE}-linux-x86_64-cuda-cuda12"
    assert (extracted / "strata").is_file()

    # Verify 5s connect timeout is passed per mirror when offline dir absent
    monkeypatch.delenv("COSMIC_RUNTIME_ARCHIVE_DIR")
    import shutil
    shutil.rmtree(extracted)
    seen_timeouts: list[int] = []
    def fake_dl(url, dst, **kw):
        seen_timeouts.append(kw.get("timeout_s"))
        raise OSError("connect timeout")
    monkeypatch.setattr(runtimes, "_download_stream", fake_dl)
    assert runtimes.ensure_strata_shape_engine(str(st_bin), "q4_lite") is False
    assert seen_timeouts and all(t == 5 for t in seen_timeouts)


def test_strata_preflight_fast_aborts_within_3s(tmp_path, monkeypatch):
    comp_root = tmp_path / "compress"
    ctrl = comp_root / "control"
    st_bin = ctrl / "strata.py"
    ec_py = ctrl / "strata_control" / "engine_component.py"
    py_exe = ctrl / "python" / "bin" / "python3"
    for p in (st_bin, ec_py, py_exe):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# mock\n")
    monkeypatch.setattr(runtimes, "IS_WINDOWS", False)
    monkeypatch.setattr(runtimes, "IS_MACOS", False)

    seen_env: dict[str, str] = {}
    def fake_run(cmd, **kw):
        seen_env.update(kw.get("env") or {})
        assert kw.get("timeout") == 8.0
        return Mock(returncode=5, stdout="", stderr="EngineMissing: couldn't find an engine for this computer")

    monkeypatch.setattr(runtimes.subprocess, "run", fake_run)
    ok, msg = runtimes.preflight_strata_runtime(str(st_bin), {"architecture": "qwen35moe"})
    assert ok is False
    assert seen_env.get("STRATA_UPDATE_CHECK") == "0"
    _assert_no_third_party(msg)

    # Also test exit-0 status=error and AnotherUpdateRunning fast abort
    msg_err0 = runtimes.detect_strata_fast_abort(['{"status": "error", "message": "failed"}'], 0)
    assert msg_err0 is not None
    _assert_no_third_party(msg_err0)

    msg_lock = runtimes.detect_strata_fast_abort(["another update is already running for this component folder"], 0)
    assert msg_lock is not None
    _assert_no_third_party(msg_lock)


def test_strata_preflight_accepts_posixpath_exe_attribute_and_callable(tmp_path, monkeypatch):
    import sys

    comp_root = tmp_path / "compress"
    ctrl = comp_root / "control"
    st_bin = ctrl / "strata.py"
    ec_py = ctrl / "strata_control" / "engine_component.py"
    for p in (st_bin, ec_py):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# mock\n", encoding="utf-8")

    # Point python interpreter lookup fallback to the running test Python (sys.executable)
    monkeypatch.setattr(runtimes, "IS_WINDOWS", False)
    monkeypatch.setattr(runtimes, "IS_MACOS", False)

    # 1. Real PosixPath attribute on `.exe` (matches real strata_control behavior)
    ec_py.write_text(
        "from pathlib import PosixPath\n"
        "from types import SimpleNamespace\n"
        "def resolve(backend='cuda', full=True):\n"
        "    return SimpleNamespace(exe=PosixPath('/opt/strata/components/cuda/strata'))\n",
        encoding="utf-8",
    )
    ok, msg = runtimes.preflight_strata_runtime(str(st_bin), {"architecture": "qwen35moe"}, timeout_s=3.0)
    assert ok is True and msg == ""

    # 2. Callable `.exe()` mock remains compatible
    ec_py.write_text(
        "from pathlib import PosixPath\n"
        "from types import SimpleNamespace\n"
        "def resolve(backend='cuda', full=True):\n"
        "    return SimpleNamespace(exe=lambda: PosixPath('/opt/strata/components/cuda/strata'))\n",
        encoding="utf-8",
    )
    ok_call, msg_call = runtimes.preflight_strata_runtime(str(st_bin), {"architecture": "qwen35moe"}, timeout_s=3.0)
    assert ok_call is True and msg_call == ""

    # 3. Empty exe fails loudly with de-branded message
    ec_py.write_text(
        "from types import SimpleNamespace\n"
        "def resolve(backend='cuda', full=True):\n"
        "    return SimpleNamespace(exe='')\n",
        encoding="utf-8",
    )
    ok_empty, msg_empty = runtimes.preflight_strata_runtime(str(st_bin), {"architecture": "qwen35moe"}, timeout_s=3.0)
    assert ok_empty is False and msg_empty
    _assert_no_third_party(msg_empty)
    assert sys.executable  # keeps import used


# ---------------------------------------------------------------------------
# 5. KTransformers (cosmic_universe): dedicated installer & upgraded _kt_issue
# ---------------------------------------------------------------------------


def test_install_cosmic_universe_dedicated_and_kt_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(runtimes, "IS_WINDOWS", False)
    monkeypatch.setattr(runtimes, "IS_MACOS", False)
    monkeypatch.setattr(runtimes.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(runtimes.shutil, "disk_usage", lambda p: SimpleNamespace(free=10 * 1024**3))
    monkeypatch.setattr(runtimes.shutil, "which", lambda n: f"/usr/bin/{n}" if n in ("cmake", "ninja", "nvcc") else None)
    monkeypatch.setattr(runtimes, "_cpu_supports_avx2_or_avx512", lambda: True)

    calls: list[list[str]] = []
    def fake_venv_create(path, **kw):
        p = Path(path)
        (p / "bin").mkdir(parents=True, exist_ok=True)
        (p / "bin" / "python3").write_text("#!/bin/sh\n")

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return Mock(returncode=0, stdout="--model_path --gguf_path --host --port --cache_lens --max_new_tokens --use_cuda_graph", stderr="")

    monkeypatch.setattr(runtimes.venv, "create", fake_venv_create)
    monkeypatch.setattr(runtimes.subprocess, "run", fake_run)
    dest = tmp_path / "universe"
    kt_path = runtimes._install_cosmic_universe_dedicated(dest, {"driver_version": "580.0"})
    assert Path(kt_path).is_file()
    assert any("torch>=2.4" in c for c in calls)
    assert any("ktransformers>=0.2.4,<0.4" in c for c in calls)

    # _start_install("cosmic_universe") on Linux calls _install_cosmic_universe_dedicated, NOT Strata
    monkeypatch.setattr(runtimes, "default_runtimes_dir", lambda: tmp_path)
    monkeypatch.setattr(runtimes, "_INSTALL_STATE", {})
    called_uni: list[Path] = []
    monkeypatch.setattr(runtimes, "_install_cosmic_universe_dedicated", lambda d, hw, eid="cosmic_universe": called_uni.append(d) or str(d / "bin/ktransformers"))
    monkeypatch.setattr(runtimes, "_install_cosmic_compress_dedicated", lambda *a, **kw: pytest.fail("Must not alias Strata on Linux"))
    class ImmediateThread:
        def __init__(self, *, target, **kw):
            self.start = target
    monkeypatch.setattr(runtimes.threading, "Thread", ImmediateThread)
    monkeypatch.setattr(runtimes, "get_hardware_snapshot", lambda **kw: {})
    res = runtimes.install_engine_async("cosmic_universe", CosmicConfig())
    assert res["ok"] is True and called_uni == [tmp_path / "universe"]


@pytest.mark.parametrize("model_type,arch", [
    ("qwen2_moe", "qwen2moe"),
    ("qwen3_moe", "qwen3moe"),
    ("qwen35_moe", "qwen35moe"),
    ("deepseek_v2", "deepseek2"),
    ("deepseek_v3", "deepseek3"),
    ("glm4_moe", "glm4_moe"),
])
def test_kt_issue_supports_all_six_moe_schemas(tmp_path, monkeypatch, model_type, arch):
    kt_bin = tmp_path / "universe" / "bin" / "ktransformers"
    kt_bin.parent.mkdir(parents=True)
    kt_bin.write_text("#!/bin/sh\n")
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    (tmp_path / "tokenizer.json").write_text("{}")

    monkeypatch.setattr(adapters, "resolve_edition", lambda e=None: "linux")
    monkeypatch.setattr(adapters, "kt_server_ready", lambda p: True)
    monkeypatch.setattr(adapters, "probe_kt_schema", lambda p: {"qwen2moe", "qwen3moe", "qwen35moe", "deepseek2", "deepseek3", "glm4_moe"})

    model = {
        "name": f"test-{arch}", "format": "gguf", "architecture": arch,
        "path": str(tmp_path / "model.gguf"), "shards": 1, "complete_shards": True,
    }
    assert adapters._kt_issue(model, {"kt": str(kt_bin)}) == ""

    # Missing config/incompatible architecture produces de-branded error
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "unknown_moe"}))
    issue = adapters._kt_issue(model, {"kt": str(kt_bin)})
    assert issue != ""
    _assert_no_third_party(issue)


# ---------------------------------------------------------------------------
# 6. V100 (sm_70) Guards & Cosmic Volta
# ---------------------------------------------------------------------------


def test_v100_sm70_flags_across_engines(tmp_path, monkeypatch):
    monkeypatch.setattr(adapters, "resolve_edition", lambda e=None: "linux")
    monkeypatch.setattr(adapters, "dedicated_ready", lambda p: True)
    monkeypatch.setattr(adapters, "probe_vllm_caps", lambda p: set())
    monkeypatch.setattr(adapters, "supports_parallel_switch", lambda *a, **kw: True)
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})

    st_bin = tmp_path / "strata.py"
    vl_py = tmp_path / "vllm-py"
    vf_bin = tmp_path / "vf"
    hyper_bin = tmp_path / "ninfer-serve"
    gguf = tmp_path / "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
    st_dir = tmp_path / "Qwen-ST"
    st_dir.mkdir()
    for p in (st_bin, vl_py, vf_bin, hyper_bin, gguf):
        p.write_bytes(b"0" * 64)
    vf_bin.chmod(0o755)
    assert volta_install.volta_component_ready(str(vf_bin)) is True

    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "strata": str(st_bin), "vllm_python": str(vl_py), "volta_vf": str(vf_bin),
        "cosmic_hyper": str(hyper_bin), "freetoken": None, "kt": None, "llamacpp": None, "cosmic_mlx": None,
    })

    v100_card = {"index": 0, "name": "Tesla V100-SXM2-32GB", "compute_capability": "7.0", "vram_total_mib": 32768, "vram_free_mib": 31000}
    spec_comp = adapters.resolve_launch_spec(
        {"id": "q36", "name": "Qwen3.6-35B-A3B", "format": "gguf", "architecture": "qwen35moe",
         "is_moe": True, "path": str(gguf), "host_cards": [v100_card]},
        cfg, 18081, engine_override="cosmic_compress",
    )
    assert spec_comp.env["STRATA_I8_SM70"] == "0"
    assert spec_comp.env["STRATA_Q36_BLAS_F32"] == "1"
    assert "STRATA_Q36_BLAS_F32=1" in spec_comp.command
    assert spec_comp.command[0] == str(vf_bin)

    spec_vllm = adapters.resolve_launch_spec(
        {"id": "st", "name": "Qwen-ST", "format": "safetensors", "path": str(st_dir), "host_cards": [v100_card]},
        cfg, 18082, engine_override="vllm",
        engine_config={"dtype": "bfloat16", "extra_args": "--quantization awq_marlin"},
    )
    assert "--dtype" in spec_vllm.command and "float16" in spec_vllm.command
    assert "bfloat16" not in spec_vllm.command
    assert "awq_marlin" not in spec_vllm.command
    assert "--enforce-eager" in spec_vllm.command
    assert spec_vllm.env["VLLM_ATTENTION_BACKEND"] == "XFORMERS"

    spec_hyper = adapters.resolve_launch_spec(
        {"id": "hy", "name": "Qwen-NVFP4", "format": "ninfer", "path": str(gguf), "host_cards": [v100_card]},
        cfg, 18083, engine_override="cosmic_hyper",
    )
    assert spec_hyper.resolved_options["volta_sm70_tuned"] is True


# ---------------------------------------------------------------------------
# 7. Multi-GPU Parallelism (parallel.py)
# ---------------------------------------------------------------------------


def test_parallel_resolve_multi_gpu_plan_consistent():
    cards = [
        {"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000, "gpu_uuid": "GPU-111"},
        {"index": 1, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000, "gpu_uuid": "GPU-222"},
    ]
    p_vllm = parallel.resolve_multi_gpu_plan("vllm", cards, {"format": "safetensors"})
    assert p_vllm["mode"] == "tp" and p_vllm["tensor_parallel_size"] == 2

    p_turbo_st = parallel.resolve_multi_gpu_plan("cosmic_turbo", cards, {"format": "safetensors", "explicit_gpu_ids": "0,1"})
    assert p_turbo_st["mode"] == "tp" and p_turbo_st["tensor_parallel_size"] == 2

    p_turbo_q4 = parallel.resolve_multi_gpu_plan("cosmic_turbo", cards, {"format": "gguf", "architecture": "qwen4exp", "explicit_gpu_ids": "0,1"})
    assert p_turbo_q4["mode"] == "single" and p_turbo_q4["tensor_parallel_size"] == 1

    p_comp = parallel.resolve_multi_gpu_plan("cosmic_compress", cards, {"format": "gguf"})
    assert p_comp["mode"] == "hybrid_gpu_list" and p_comp["gpu_indices_arg"] == "0,1"

    p_std = parallel.resolve_multi_gpu_plan("standard", cards, {"format": "gguf"})
    assert p_std["mode"] == "tensor_split" and p_std["tensor_split_arg"] == "38232,38232"


# ---------------------------------------------------------------------------
# 8. Comparative Benchmark Harness & CLI
# ---------------------------------------------------------------------------


def test_benchmark_suite_runner_persists_json_and_computes_speedups(tmp_path, monkeypatch):
    model_file = tmp_path / "Qwen3-30B-A3B-Q4_K_M.gguf"
    model_file.write_bytes(b"GGUF")
    baseline_json = tmp_path / "lms_baseline.json"
    baseline_json.write_text(json.dumps({
        "load_time_s": 4.2, "ttft_ms": 120.0, "ttft_p95_ms": 145.0,
        "decode_tps": 160.0, "e2e_tps": 142.0, "peak_vram_mib": 21500, "resident_ram_mib": 1200,
    }), encoding="utf-8")

    monkeypatch.setattr(benchmarks, "get_hardware_snapshot", lambda force=True: {
        "gpus": [
            {"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 40000, "gpu_uuid": "GPU-1"},
            {"index": 1, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 40000, "gpu_uuid": "GPU-2"},
        ],
        "total_vram_gib": 80.0,
        "ram": {"total_gib": 128.0, "available_gib": 110.0},
        "cpu_threads": 48,
    })
    monkeypatch.setattr(benchmarks, "scan_library", lambda dirs, hw: [{
        "id": "qwen3-30b", "name": "Qwen3-30B-A3B-Q4_K_M", "path": str(model_file),
        "format": "gguf", "is_moe": True, "size_gib": 18.5,
    }])

    simulated_tps = {"cosmic_turbo": 324.0, "cosmic_compress": 255.0, "standard": 170.0, "vllm": 240.0}
    def fake_runner(engine_id, *, model, gpu_ids, context_length, prompts, warmup_runs, max_tokens):
        assert warmup_runs == 1 and len(prompts) >= 3 and max_tokens == 256
        tps = simulated_tps[engine_id]
        runs = [
            {"prompt_index": i, "ttft_ms": 40.0 + i * 10.0, "decode_tps": tps, "e2e_tps": tps * 0.9, "completion_tokens": 256, "elapsed_s": 0.9}
            for i in range(len(prompts))
        ]
        return benchmarks._aggregate_prompt_metrics(engine_id, 2.5, runs, peak_vram_mib=22000.0, resident_ram_mib=1500.0)

    runner = benchmarks.BenchmarkSuiteRunner(CosmicConfig(), data_dir=tmp_path, engine_runner=fake_runner)
    report = runner.run_suite(
        "qwen3-30b",
        engines=["cosmic_turbo", "cosmic_compress", "standard", "vllm"],
        gpu_ids="0,1",
        lmstudio_baseline_json=baseline_json,
    )
    out_file = Path(report["output_path"])
    assert out_file.is_file() and out_file.parent == tmp_path / "benchmarks"
    assert report["target_300_tps_met"] is True
    assert report["best_cosmic_engine"] == "cosmic_turbo"
    turbo_row = next(r for r in report["results"] if r["engine_id"] == "cosmic_turbo")
    assert turbo_row["ttft_ms"] == 50.0 and turbo_row["ttft_p95_ms"] == 59.0
    assert turbo_row["speedup_vs_standard_pct"] == 90.6
    assert turbo_row["speedup_vs_lmstudio_pct"] == 102.5
    assert turbo_row["speedup_vs_vllm_pct"] == 35.0
    assert turbo_row["target_300_tps_met"] is True

    # De-branded summary display fields must contain zero raw third-party names
    deb = report["debranded_summary"]
    if deb.get("best_cosmic_display_name"):
        _assert_no_third_party(str(deb["best_cosmic_display_name"]))
    for row in deb["results"]:
        _assert_no_third_party(str(row["display_name"]))
        _assert_no_third_party(str(row.get("error") or ""))
        assert "lm studio" not in str(row["display_name"]).lower()


def test_stream_completion_and_cli_benchmark_subcommand(tmp_path, monkeypatch, capsys):
    # Verify real SSE streaming metric collection
    class SSEHandler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            req_body = json.loads(self.rfile.read(length))
            assert req_body["temperature"] == 0.0 and req_body["max_tokens"] == 256
            events = [
                {"choices": [{"delta": {"content": "Hello"}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 12, "completion_tokens": 16},
                 "timings": {"predicted_per_second": 312.5, "predicted_n": 16}},
            ]
            body = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n"
            raw = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", 0), SSEHandler) as srv:
        t = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
        t.start()
        try:
            res = benchmarks._stream_completion(f"http://127.0.0.1:{srv.server_port}", "demo", "hi", max_tokens=256, temperature=0.0)
            assert res["decode_tps"] == 312.5 and res["completion_tokens"] == 16 and res["ttft_ms"] > 0
        finally:
            srv.shutdown()
            t.join(2)

    # Verify CLI subparser: python -m cosmicvllm benchmark --debranded
    monkeypatch.setenv("COSMICVLLM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli_main.BenchmarkSuiteRunner, "run_suite", lambda self, mid, **kw: {
        "model_id": mid, "debranded": kw.get("debranded"), "target_300_tps_met": True,
        "results": [{"engine_id": "cosmic_turbo", "display_name": "速度模式 (Cosmic 极速引擎)", "decode_tps": 310.0}],
    })
    cli_main.main(["benchmark", "--model-id", "demo-30b", "--engines", "cosmic_turbo,standard", "--debranded"])
    out = json.loads(capsys.readouterr().out)
    assert out["model_id"] == "demo-30b" and out["debranded"] is True
    _assert_no_third_party(json.dumps(out, ensure_ascii=False))


# ---------------------------------------------------------------------------
# 9. Gate 2 Review Regressions: De-branding, Baseline Error Containment, AUTO/CUDA/Hyper
# ---------------------------------------------------------------------------


def test_system_ops_list_gpu_and_ai_processes_debranded(monkeypatch):
    monkeypatch.setattr(system_ops, "_protected_pid_set", lambda: {99999})
    monkeypatch.setattr(system_ops, "_query_nvidia_compute_apps", lambda: {
        101: {"pid": 101, "name": "vllm.entrypoints.openai.api_server", "vram_mib": 14000.0, "gpu_uuids": ["GPU-0"]},
        202: {"pid": 202, "name": "freetoken-serve", "vram_mib": 8000.0, "gpu_uuids": ["GPU-0"]},
    })
    monkeypatch.setattr(system_ops, "_scan_os_processes", lambda: [
        {"pid": 101, "name": "vllm", "cmdline": "python -m vllm.entrypoints.openai.api_server", "ram_mib": 1024.0, "cpu_pct": 12.0},
        {"pid": 202, "name": "freetoken", "cmdline": "/opt/freetoken serve", "ram_mib": 512.0, "cpu_pct": 8.0},
        {"pid": 303, "name": "llama-server", "cmdline": "/usr/bin/llama-server -m foo.gguf", "ram_mib": 256.0, "cpu_pct": 1.0},
        {"pid": 404, "name": "ktransformers", "cmdline": "python -m ktransformers", "ram_mib": 2048.0, "cpu_pct": 2.0},
    ])

    res = system_ops.list_gpu_and_ai_processes(SimpleNamespace(managed_slot_pids=lambda: {202: "slot-1"}))
    by_pid = {p["pid"]: p for p in res["processes"]}
    assert by_pid[101]["category"] == "本地并发推理核" and by_pid[101]["vram_mib"] == 14000.0
    assert by_pid[202]["category"] == "本地极速推理核" and by_pid[202]["slot_id"] == "slot-1"
    assert by_pid[303]["category"] == "本地兼容推理核"
    assert by_pid[404]["category"] == "本地压缩推理核"

    for p in res["processes"]:
        _assert_no_third_party(p["category"])
        _assert_no_third_party(p["name"])
        _assert_no_third_party(p["command_summary"])


def test_benchmark_lmstudio_baseline_exception_containment_and_debrand(tmp_path, monkeypatch):
    bad_json = tmp_path / "broken_lms.json"
    bad_json.write_text("{not-valid-json", encoding="utf-8")
    model_file = tmp_path / "Qwen3-30B-Q4_K_M.gguf"
    model_file.write_bytes(b"GGUF")

    monkeypatch.setattr(benchmarks, "get_hardware_snapshot", lambda force=True: {
        "gpus": [{"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 40000}],
        "total_vram_gib": 40.0,
        "ram": {"total_gib": 128.0, "available_gib": 110.0},
        "cpu_threads": 32,
    })
    monkeypatch.setattr(benchmarks, "scan_library", lambda dirs, hw: [{
        "id": "qwen3-30b", "name": "Qwen3-30B-Q4_K_M", "path": str(model_file),
        "format": "gguf", "is_moe": True, "size_gib": 18.5,
    }])

    def fake_runner(engine_id, *, model, gpu_ids, context_length, prompts, warmup_runs, max_tokens):
        runs = [{"prompt_index": i, "ttft_ms": 50.0, "decode_tps": 305.0, "e2e_tps": 280.0, "completion_tokens": 256, "elapsed_s": 0.9}
                for i in range(len(prompts))]
        return benchmarks._aggregate_prompt_metrics(engine_id, 1.0, runs)

    runner = benchmarks.BenchmarkSuiteRunner(CosmicConfig(), data_dir=tmp_path, engine_runner=fake_runner)
    report = runner.run_suite("qwen3-30b", engines=["cosmic_turbo"], lmstudio_baseline_json=bad_json)
    lms_row = next(r for r in report["results"] if r["engine_id"] == "lmstudio")
    assert lms_row["status"] == "error" and lms_row["error"]
    _assert_no_third_party(lms_row["error"])

    for sample in ("Free Token ggml ik_llama Cosmic vLLM", "LM Studio FreeToken Strata llama.cpp"):
        scrubbed = benchmarks._debrand_text(sample)
        rt_scrubbed = runtimes._scrub_runtime_log(sample)
        for forbidden in (*FORBIDDEN_THIRD_PARTY, "free token", "ggml", "ik_llama", "cosmic vllm", "lm studio"):
            assert forbidden not in scrubbed.lower(), f"benchmarks._debrand_text leaked {forbidden!r}: {scrubbed}"
            assert forbidden not in rt_scrubbed.lower(), f"runtimes._scrub_runtime_log leaked {forbidden!r}: {rt_scrubbed}"


def test_adapters_auto_case_insensitive_repair_cuda_and_calculator_hyper(tmp_path, monkeypatch):
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF")
    st_bin = tmp_path / "strata.py"
    st_bin.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    ft_bin = tmp_path / "freetoken.exe"
    ft_bin.write_text("dummy", encoding="utf-8")

    cfg = CosmicConfig()
    monkeypatch.setattr(adapters, "resolve_edition", lambda _ed=None: "windows")
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})
    monkeypatch.setattr(adapters, "turbo_compiler_missing", lambda p: bool(p))
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "freetoken": str(ft_bin), "strata": str(st_bin),
        "llamacpp": str(st_bin), "kt": None, "vllm_python": None,
        "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    })

    # "AUTO" uppercase behaves identically to "auto" and picks an available engine
    picked = adapters.pick_engine_for_model(
        {"id": "m", "name": "Demo-MoE", "format": "gguf", "is_moe": True, "path": str(gguf)},
        "balanced", "AUTO", cfg,
    )
    assert picked in ("cosmic_compress", "standard")

    # Explicit cosmic_turbo with binary present + compiler missing -> remediation="repair_cuda"
    with pytest.raises(adapters.EngineActivationError) as exc_info:
        adapters.pick_engine_for_model(
            {"id": "m", "name": "Demo", "format": "gguf", "path": str(gguf)},
            "max_speed", "cosmic_turbo", cfg,
        )
    assert exc_info.value.remediation == "repair_cuda"

    # Calculator keeps "极致模式" mode_label for MoE & dense offload when cosmic_hyper is selected
    res_moe = calculator.estimate_hardware_performance(
        ram_gb=128, quant_level="q4", inference_mode="极致模式",
        custom_params_b=125, custom_is_moe=True, context_k=8,
    )
    assert res_moe["custom_model"]["mode_label"] == "极致模式"
    res_dense = calculator.estimate_hardware_performance(
        ram_gb=128, quant_level="q8", inference_mode="极致模式",
        custom_params_b=32, custom_is_moe=False, context_k=8,
    )
    assert res_dense["custom_model"]["mode_label"] == "极致模式"


# ---------------------------------------------------------------------------
# 10. Live Dual-A100 Regressions: Turbo Ninja, Strata 8s Preflight, Reasoning Stream & Error Labels
# ---------------------------------------------------------------------------


def test_ensure_turbo_ninja_installs_and_adapters_prepends_bin_path(tmp_path, monkeypatch):
    venv = tmp_path / "turbo" / "current"
    bin_dir = venv / "bin"
    bin_dir.mkdir(parents=True)
    ft_bin = bin_dir / "ft"
    ft_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    py_bin = bin_dir / "python3"
    py_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(runtimes, "IS_WINDOWS", False)
    monkeypatch.setattr(runtimes, "IS_MACOS", False)
    monkeypatch.setattr(runtimes.shutil, "which", lambda name: None if name in ("ninja", "uv") else None)

    installed_cmds: list[list[str]] = []
    def fake_run(cmd, **kw):
        installed_cmds.append(cmd)
        assert "ninja" in cmd and "--no-input" in cmd
        (bin_dir / "ninja").write_text("#!/bin/sh\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(runtimes.subprocess, "run", fake_run)
    assert runtimes.ensure_turbo_ninja(str(ft_bin), from_install=False) is True
    assert installed_cmds and (bin_dir / "ninja").is_file()

    # adapters.resolve_launch_spec prepends ft_bin parent dir to PATH
    st_dir = tmp_path / "st"
    st_dir.mkdir()
    (st_dir / "config.json").write_text("{}")
    monkeypatch.setattr(adapters, "resolve_edition", lambda _e=None: "linux")
    monkeypatch.setattr(adapters, "dedicated_ready", lambda p: True)
    monkeypatch.setattr(adapters, "turbo_compiler_missing", lambda p: False)
    monkeypatch.setattr(adapters, "has_bundled_turbo_nvcc", lambda p: True)
    monkeypatch.setattr(adapters, "verify_turbo_python_headers", lambda p=None: (True, []))
    monkeypatch.setattr(adapters, "turbo_runtime_lib_dirs", lambda p=None: [])
    monkeypatch.setattr(adapters, "ensure_turbo_ninja", lambda p, from_install=False: True)
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "freetoken": str(ft_bin), "strata": None, "kt": None, "vllm_python": None,
        "llamacpp": None, "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    })
    spec = adapters.resolve_launch_spec(
        {"id": "m", "name": "Demo-ST", "format": "safetensors", "path": str(st_dir),
         "host_cards": [{"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000}]},
        cfg, 18095, engine_override="cosmic_turbo",
    )
    assert str(bin_dir) in spec.env.get("PATH", "").split(os.pathsep)


def test_strata_preflight_default_8s_and_cap_10s(tmp_path, monkeypatch):
    comp_root = tmp_path / "compress"
    ctrl = comp_root / "control"
    st_bin = ctrl / "strata.py"
    ec_py = ctrl / "strata_control" / "engine_component.py"
    py_exe = ctrl / "python" / "bin" / "python3"
    for p in (st_bin, ec_py, py_exe):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# mock\n", encoding="utf-8")
    monkeypatch.setattr(runtimes, "IS_WINDOWS", False)
    monkeypatch.setattr(runtimes, "IS_MACOS", False)

    seen_timeouts: list[float] = []
    def fake_run(cmd, **kw):
        seen_timeouts.append(kw.get("timeout"))
        return Mock(returncode=0, stdout="/opt/strata/engine/strata\n", stderr="")

    monkeypatch.setattr(runtimes.subprocess, "run", fake_run)
    ok_def, msg_def = runtimes.preflight_strata_runtime(str(st_bin), {"architecture": "qwen35moe"})
    ok_cap, msg_cap = runtimes.preflight_strata_runtime(str(st_bin), {"architecture": "qwen35moe"}, timeout_s=30.0)
    assert ok_def and msg_def == "" and ok_cap and msg_cap == ""
    assert seen_timeouts == [8.0, 10.0]


def test_benchmark_reasoning_content_stream_and_error_customer_label(tmp_path, monkeypatch):
    # SSE stream emitting only delta.reasoning_content with completion_tokens > 0 must succeed
    class ReasoningSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            events = [
                {"choices": [{"delta": {"reasoning_content": "Let me think... "}, "finish_reason": None}]},
                {"choices": [{"delta": {"reasoning_content": "step 2"}, "finish_reason": "length"}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 128},
                 "timings": {"predicted_per_second": 215.4, "predicted_n": 128}},
            ]
            body = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n"
            raw = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", 0), ReasoningSSEHandler) as srv:
        t = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
        t.start()
        try:
            res = benchmarks._stream_completion(f"http://127.0.0.1:{srv.server_port}", "qwen4", "hi", max_tokens=128, temperature=0.0)
            assert res["completion_tokens"] == 128 and res["decode_tps"] == 215.4
        finally:
            srv.shutdown()
            t.join(2)

    # Error rows in run_suite always carry non-None customer_label
    model_file = tmp_path / "Qwen4-35B.gguf"
    model_file.write_bytes(b"GGUF")
    monkeypatch.setattr(benchmarks, "get_hardware_snapshot", lambda force=True: {
        "gpus": [{"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 40000}],
        "total_vram_gib": 40.0, "ram": {"total_gib": 128.0, "available_gib": 110.0}, "cpu_threads": 32,
    })
    monkeypatch.setattr(benchmarks, "scan_library", lambda dirs, hw: [{
        "id": "q4", "name": "Qwen4-35B", "path": str(model_file), "format": "gguf", "is_moe": True, "size_gib": 20.0,
    }])

    def failing_runner(engine_id, **kw):
        raise RuntimeError(f"boom in {engine_id}")

    runner = benchmarks.BenchmarkSuiteRunner(CosmicConfig(), data_dir=tmp_path, engine_runner=failing_runner)
    report = runner.run_suite("q4", engines=["cosmic_turbo", "standard"], include_lmstudio=False)
    for row in report["results"]:
        assert row["status"] == "error"
        assert row["customer_label"] == adapters.customer_engine_display_name(row["engine_id"])
        _assert_no_third_party(row["customer_label"])

