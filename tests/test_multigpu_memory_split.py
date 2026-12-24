"""Tests for multi-GPU row-parallel memory splitting, hybrid VRAM+RAM budgeting, CUDA 13 header isolation, and KTransformers multi-GPU launch."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from cosmicvllm import parallel, runtimes
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters


A100_0 = {
    "index": 0, "name": "NVIDIA A100-SXM4-40GB", "device_hex": "20B0",
    "vram_total_mib": 40960, "vram_free_mib": 39500, "gpu_uuid": "GPU-a100-0000",
}
A100_1 = {
    "index": 1, "name": "NVIDIA A100-SXM4-40GB", "device_hex": "20B0",
    "vram_total_mib": 40960, "vram_free_mib": 39500, "gpu_uuid": "GPU-a100-1111",
}
V100_0 = {
    "index": 0, "name": "Tesla V100-SXM2-16GB", "device_hex": "1DB1",
    "vram_total_mib": 16384, "vram_free_mib": 15800, "gpu_uuid": "GPU-v100-0000",
    "volta_revive_supported": True,
}
V100_1 = {
    "index": 1, "name": "Tesla V100-SXM2-16GB", "device_hex": "1DB1",
    "vram_total_mib": 16384, "vram_free_mib": 15800, "gpu_uuid": "GPU-v100-1111",
    "volta_revive_supported": True,
}
RTX4070 = {
    "index": 1, "name": "NVIDIA GeForce RTX 4070", "device_hex": "2786",
    "vram_total_mib": 12288, "vram_free_mib": 11600, "gpu_uuid": "GPU-4070-1111",
}
RTX3080_20G = {
    "index": 0, "name": "NVIDIA GeForce RTX 3080 20GB", "device_hex": "2206",
    "vram_total_mib": 20480, "vram_free_mib": 19500, "gpu_uuid": "GPU-3080-0000",
}


def test_homogeneous_multi_gpu_uses_row_parallel_while_heterogeneous_uses_layer():
    caps = {"--split-mode", "--tensor-split"}
    # Homogeneous 2x A100 -> true parallel row split
    args_a100 = parallel.layer_args([A100_0, A100_1], caps, "", True)
    assert args_a100[:2] == ["--split-mode", "row"]
    assert args_a100[2:] == ["--tensor-split", "38732,38732"]

    # Homogeneous 2x V100 -> true parallel row split
    args_v100 = parallel.layer_args([V100_0, V100_1], caps, "", True)
    assert args_v100[:2] == ["--split-mode", "row"]
    assert args_v100[2:] == ["--tensor-split", "15032,15032"]

    # Heterogeneous V100 + RTX 4070 -> safe layer split
    args_mixed = parallel.layer_args([V100_0, RTX4070], caps, "", True)
    assert args_mixed[:2] == ["--split-mode", "layer"]


def test_hybrid_memory_budget_catches_dual_a100_31gb_ram_oom_and_allows_3080_128gb():
    qwen4_35b = {"size_gib": 32.77, "is_moe": True, "architecture": "qwen4exp", "format": "gguf"}
    b_a100 = parallel.compute_hybrid_memory_budget(
        [A100_0, A100_1], qwen4_35b, total_ram_gib=31.0, free_ram_gib=26.0, ctx=8192
    )
    assert b_a100["fits_multi_gpu_vram"] is True
    assert b_a100["placement"] == "multi_gpu_full_vram"
    assert b_a100["recommended_split_mode"] == "row"
    assert b_a100["host_ram_tight"] is True
    assert b_a100["single_gpu_oom_risk"] is True
    assert b_a100["safe_host_moe_cache_mib"] == 0

    moe_120b = {"size_gib": 72.0, "is_moe": True, "architecture": "qwen3moe", "format": "gguf"}
    b_3080 = parallel.compute_hybrid_memory_budget(
        [RTX3080_20G], moe_120b, total_ram_gib=128.0, free_ram_gib=115.0, ctx=8192
    )
    assert b_3080["placement"] == "hybrid_single_gpu_ram"
    assert b_3080["host_ram_tight"] is False
    assert b_3080["safe_ram_gib"] >= 95.0
    assert b_3080["safe_host_moe_cache_mib"] > 0


def test_dual_a100_31gb_ram_auto_routes_away_from_single_gpu_oom(tmp_path, monkeypatch):
    ft_bin = tmp_path / "ft"
    st_bin = tmp_path / "strata.py"
    for p in (ft_bin, st_bin):
        p.write_text("#!/bin/sh\n")
    monkeypatch.setattr(adapters, "resolve_edition", lambda e=None: "linux")
    monkeypatch.setattr(adapters, "dedicated_ready", lambda p: True)
    monkeypatch.setattr(adapters, "turbo_compiler_missing", lambda p: False)
    monkeypatch.setattr(adapters, "supports_parallel_switch", lambda *a, **kw: True)
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})
    monkeypatch.setattr(adapters, "preflight_strata_runtime", lambda *a, **kw: (True, ""))
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "freetoken": str(ft_bin), "strata": str(st_bin), "kt": None, "vllm_python": None,
        "llamacpp": None, "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    })

    qwen4_35b = {
        "id": "q4-35b", "name": "Qwen4-35B-A3B-UD-Q4_K_M", "architecture": "qwen4exp",
        "format": "gguf", "is_moe": True, "size_gib": 32.77, "path": str(tmp_path / "q4.gguf"),
        "explicit_gpu_ids": "0,1", "host_cards": [A100_0, A100_1],
        "host_vram_gib": 80.0, "host_free_vram_gib": 77.0, "host_gpu_available": True,
        "host_total_ram_gib": 31.0, "host_free_ram_gib": 26.0,
    }
    spec = adapters.resolve_launch_spec(qwen4_35b, cfg, 18091, mode="max_speed", engine_override="auto")
    assert spec.engine_id == "cosmic_compress"
    assert "--gpu" in spec.command
    assert "0,1" in spec.command


def test_turbo_isolates_cu13_headers_and_skips_unbounded_moe_cache_on_tight_ram(tmp_path, monkeypatch):
    venv = tmp_path / "turbo_venv"
    ft_bin = venv / "bin" / "ft"
    cu13_nvcc = venv / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "bin" / "nvcc"
    cu13_inc = venv / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "include"
    cu13_lib = venv / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "lib"
    for d in (ft_bin.parent, cu13_nvcc.parent, cu13_inc, cu13_lib):
        d.mkdir(parents=True, exist_ok=True)
    ft_bin.write_text("#!/bin/sh\n")
    cu13_nvcc.write_text("#!/bin/sh\n")
    (cu13_inc / "cuda_texture_types.h").write_text("// cu13 header\n")

    monkeypatch.setattr(adapters, "resolve_edition", lambda e=None: "linux")
    monkeypatch.setattr(adapters, "dedicated_ready", lambda p: True)
    monkeypatch.setattr(adapters, "turbo_compiler_missing", lambda p: False)
    monkeypatch.setattr(adapters, "ensure_turbo_ninja", lambda *a, **kw: True)
    monkeypatch.setattr(adapters, "has_bundled_turbo_nvcc", lambda *a, **kw: True)
    monkeypatch.setattr(adapters, "supports_parallel_switch", lambda *a, **kw: True)
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})
    monkeypatch.setattr(runtimes, "IS_WINDOWS", False)
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "freetoken": str(ft_bin), "strata": None, "kt": None, "vllm_python": None,
        "llamacpp": None, "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    })

    model = {
        "id": "m1", "name": "Qwen3-30B-A3B", "architecture": "qwen3moe", "format": "gguf",
        "is_moe": True, "size_gib": 20.0, "path": str(tmp_path / "m.gguf"),
        "host_cards": [A100_0], "host_vram_gib": 40.0, "host_free_vram_gib": 39.0,
        "host_gpu_available": True, "host_total_ram_gib": 24.0, "host_free_ram_gib": 18.0,
    }
    spec = adapters.resolve_launch_spec(model, cfg, 18092, mode="max_speed", engine_override="cosmic_turbo", context_length=32768)
    assert str(cu13_inc) in spec.env.get("CPATH", "")
    assert str(cu13_inc) in spec.env.get("CPLUS_INCLUDE_PATH", "")
    assert f"-I{cu13_inc}" in spec.env.get("NVCC_PREPEND_FLAGS", "")
    assert spec.env.get("FREETOKEN_ALLOW_CUDA_MISMATCH") == "1"
    # Tight host RAM must NOT pass unbounded --moe-cache-auto
    assert "--moe-cache-auto" not in spec.command
    assert "--memory-ratio" in spec.command


def test_ktransformers_universe_core_wires_multigpu_and_cpu_infer_and_volta(tmp_path, monkeypatch):
    kt_bin = tmp_path / "ktransformers"
    kt_bin.write_text("#!/bin/sh\n")
    monkeypatch.setattr(adapters, "resolve_edition", lambda e=None: "linux")
    monkeypatch.setattr(adapters, "dedicated_ready", lambda p: True)
    monkeypatch.setattr(adapters, "kt_server_ready", lambda p: True)
    monkeypatch.setattr(adapters, "_kt_issue", lambda m, b: "")
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "freetoken": None, "strata": None, "kt": str(kt_bin), "vllm_python": None,
        "llamacpp": None, "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    })

    model = {
        "id": "m-v100", "name": "DeepSeek-MoE-120B", "architecture": "deepseek2", "format": "gguf",
        "is_moe": True, "size_gib": 60.0, "path": str(tmp_path / "ds.gguf"),
        "host_cards": [V100_0, V100_1], "host_vram_gib": 32.0, "host_free_vram_gib": 31.0,
        "host_gpu_available": True, "host_total_ram_gib": 128.0, "host_free_ram_gib": 110.0,
        "host_cpu_threads": 24,
    }
    spec = adapters.resolve_launch_spec(model, cfg, 18093, mode="memory_tier", engine_override="cosmic_universe")
    assert spec.internal_driver == "universe_core"
    assert "--cpu_infer" in spec.command
    assert "GPU-v100-0000,GPU-v100-1111" in spec.env.get("CUDA_VISIBLE_DEVICES", "")
    assert "COSMIC_GPU_MAX_MEMORY" in spec.env
    assert spec.env.get("CUDA_CACHE_MAXSIZE") == "2147483648"
    assert spec.resolved_options.get("volta_linux_opt_active") is True


def test_dual_v100_standard_engine_uses_row_parallel_and_volta_tuning(tmp_path, monkeypatch):
    lc_bin = tmp_path / "llama-server"
    lc_bin.write_text("#!/bin/sh\n")
    monkeypatch.setattr(adapters, "resolve_edition", lambda e=None: "linux")
    monkeypatch.setattr(adapters, "probe_llama_server_caps", lambda _: {"--split-mode", "--tensor-split", "-fa"})
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {
        "freetoken": None, "strata": None, "kt": None, "vllm_python": None,
        "llamacpp": str(lc_bin), "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    })

    model = {
        "id": "v100-35b", "name": "Qwen4-35B-A3B-Q4", "architecture": "qwen4exp", "format": "gguf",
        "is_moe": True, "size_gib": 20.0, "path": str(tmp_path / "q4.gguf"),
        "explicit_gpu_ids": "0,1", "host_cards": [V100_0, V100_1],
        "host_vram_gib": 32.0, "host_free_vram_gib": 31.0, "host_gpu_available": True,
        "host_total_ram_gib": 31.0, "host_free_ram_gib": 26.0,
    }
    spec = adapters.resolve_launch_spec(model, cfg, 18094, mode="balanced", engine_override="standard")
    assert "--split-mode" in spec.command
    idx = spec.command.index("--split-mode")
    assert spec.command[idx + 1] == "row"
    assert "2 卡张量并行" in spec.resolved_options.get("plan_summary", "")
    assert spec.env.get("CUDA_CACHE_MAXSIZE") == "2147483648"
