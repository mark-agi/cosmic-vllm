"""The public profile and the process it actually starts are distinct."""
import json

import pytest

from cosmicvllm import runtimes
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters as a


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("COSMICVLLM_EDITION", "linux")
    bins = dict(freetoken=None, strata=None, kt=None, vllm_python=None, cosmic_mlx=None)
    for key in ("strata", "llamacpp", "cosmic_mlx", "freetoken"):
        p = tmp_path / key
        p.touch()
        bins[key] = str(p)
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: bins)
    monkeypatch.setattr(a, "gguf_core_ready", lambda path: bool(path))
    monkeypatch.setattr(a, "probe_llama_server_caps", lambda _: set())
    monkeypatch.setattr(a, "get_install_states", lambda: {})
    return cfg, bins


Q36 = {"format": "gguf", "name": "Qwen3.6-35B-A3B-UD-Q4_K_XL",
       "architecture": "qwen35moe", "is_moe": True, "path": "model.gguf"}


def assert_route(cfg, model, engine, driver, mode="balanced"):
    plan = a.preview_load_plan(model, cfg, {}, mode=mode, engine_override=engine)
    spec = a.resolve_launch_spec(model, cfg, 18088, mode=mode, engine_override=engine)
    assert plan["available"] and plan["backend_driver"] == spec.internal_driver == driver
    return spec


@pytest.mark.parametrize("platform", ["windows", "macos", "linux"])
@pytest.mark.parametrize("alias", ["kt", "KTransformers"])
def test_concrete_kt_request_cannot_launch_a_different_program(rig, platform, alias, monkeypatch):
    cfg, _ = rig
    monkeypatch.setenv("COSMICVLLM_EDITION", platform)
    model = dict(Q36, format="mlx") if platform == "macos" else Q36
    plan = a.preview_load_plan(model, cfg, {}, engine_override=alias)
    assert not plan["available"] and not plan["backend_driver"] and "KTransformers" in plan["launch_error"]
    with pytest.raises(RuntimeError, match="KTransformers"):
        a.resolve_launch_spec(model, cfg, 18088, engine_override=alias)


@pytest.mark.parametrize("platform", ["windows", "linux"])
def test_strata_profiles_with_unrelated_executable(rig, tmp_path, monkeypatch, platform):
    cfg, bins = rig
    monkeypatch.setenv("COSMICVLLM_EDITION", platform)
    unrelated = tmp_path / "kt"
    unrelated.touch()
    bins["kt"] = str(unrelated)
    monkeypatch.setattr(runtimes, "_dedicated_help", lambda *_: "kt run, kt doctor")
    assert not runtimes.kt_server_ready(bins["kt"])
    balanced = assert_route(cfg, Q36, "strata", "compress_core")
    small = assert_route(cfg, Q36, "cosmic_universe", "compress_core")
    assert "prefill=512" not in balanced.command and "prefill=512" in small.command
    assert all(s.resolved_options["kv"] == "fp16" for s in (balanced, small))
    assert_route(cfg, Q36, "freetoken", "turbo_core")


def test_kt_server_checks_directory_and_architecture(rig, tmp_path, monkeypatch):
    cfg, bins = rig
    server = tmp_path / "ktransformers"
    server.touch()
    bins["kt"] = str(server)
    monkeypatch.setattr(runtimes, "_dedicated_help", lambda *_:
                        "--host --port --model_path --gguf_path --use_cuda_graph --cache_lens --max_new_tokens")
    assert runtimes.kt_server_ready(bins["kt"])
    # Even when the legacy server exists, Qwen3.6 uses its matching Strata profile.
    assert_route(cfg, Q36, "cosmic_universe", "compress_core")
    model_file = tmp_path / "Qwen3-30B-A3B.gguf"
    model_file.touch()
    model = dict(Q36, path=str(model_file), name=model_file.stem, architecture="qwen3moe")
    with pytest.raises(RuntimeError, match="config.json"):
        a.resolve_launch_spec(model, cfg, 18088, engine_override="kt")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "deepseek_v3"}))
    (tmp_path / "tokenizer.json").touch()
    with pytest.raises(RuntimeError, match="架构"):
        a.resolve_launch_spec(model, cfg, 18088, engine_override="kt")
    config.write_text(json.dumps({"model_type": "qwen3_moe"}))
    spec = assert_route(cfg, model, "kt", "universe_core")
    assert spec.command[0] == str(server)
    assert spec.command[spec.command.index("--gguf_path") + 1] == str(tmp_path)
    with pytest.raises(RuntimeError, match="V100"):
        a.resolve_launch_spec(dict(model, host_has_volta_gpu=True), cfg, 18088, engine_override="kt")
    (tmp_path / "unrelated.gguf").touch()
    with pytest.raises(RuntimeError, match="独立"):
        a.resolve_launch_spec(model, cfg, 18088, engine_override="kt")
    with pytest.raises(RuntimeError, match="GGUF"):
        a.resolve_launch_spec(dict(model, format="safetensors"), cfg, 18088, engine_override="kt")


def test_incompatible_model_hides_estimates_and_explains_auto_choice(rig):
    cfg, _ = rig
    dense = dict(Q36, architecture="qwen35", name="Qwen3.6-27B", is_moe=False)
    plan = a.preview_load_plan(dense, cfg, {}, mode="memory_tier")
    assert plan["available"] and plan["backend_driver"] == "native_cuda_core"
    assert "GGUF" in plan["fallback_reason"]
    for tier in ("cosmic_universe", "cosmic_compress"):
        row = plan["mode_estimates"][tier]
        assert not row["available"] and row["backend_driver"] is None and row["launch_error"]
        assert "tok/s" not in row["estimated_tps_range"]


def test_mlx_scoped_to_mac_and_memory_tier_preserved(rig, monkeypatch):
    cfg, _ = rig
    with pytest.raises(RuntimeError, match="macOS"):
        a.resolve_launch_spec(Q36, cfg, 18088, engine_override="apple_mlx")
    monkeypatch.setenv("COSMICVLLM_EDITION", "macos")
    model = dict(Q36, format="mlx")
    spec = assert_route(cfg, model, "auto", "cosmic_apple_mlx", mode="memory_tier")
    assert spec.engine_id == "cosmic_universe"
    for alias in ("strata", "freetoken"):
        with pytest.raises(RuntimeError, match="CUDA"):
            a.resolve_launch_spec(model, cfg, 18088, engine_override=alias)


@pytest.mark.parametrize("tier,kv,preview_kv,cli_kv", [
    ("cosmic_compress", "iso4", "q8_0", "int8"),
    ("cosmic_compress", "fp16", "f16", "fp16"),
    ("cosmic_compress", None, "q8_0", "int8"),
    ("cosmic_universe", "iso4", "q4_0", "q4_0"),
])
def test_flash_next_preview_matches_strata_kv(rig, tier, kv, preview_kv, cli_kv):
    cfg, _ = rig
    model = dict(Q36, name="Qwen3.8-Flash-Next-GSQ-RCO-Q2_0", architecture="qwen4exp")
    plan = a.preview_load_plan(model, cfg, {}, engine_override=tier, kv_cache=kv)
    spec = a.resolve_launch_spec(model, cfg, 18088, engine_override=tier, kv_cache=kv)
    assert plan["kv_type"] == preview_kv and spec.resolved_options["kv"] == cli_kv
    assert spec.command[spec.command.index("--kv") + 1] == cli_kv


def test_preview_distinguishes_engine_managed_kv_from_requested_argument(rig):
    cfg, _ = rig
    explicit = a.preview_load_plan(Q36, cfg, {}, engine_override="cosmic_universe")
    assert explicit["backend_driver"] == "compress_core" and explicit["kv_managed_by_engine"]
    assert explicit["mode_estimates"]["cosmic_turbo"]["backend_driver"] == "turbo_core"
    assert explicit["recommended_engine"] == "cosmic_turbo"
    flash = dict(Q36, name="Qwen3.8-Flash-Next-GSQ-RCO-Q2_0", architecture="qwen4exp")
    assert a.preview_load_plan(flash, cfg, {}, engine_override="cosmic_turbo")["recommended_engine"] == "cosmic_compress"


def test_strata_drafting_switch_is_auto_or_off(rig):
    cfg, _ = rig
    for enabled in (True, False):
        spec = a.resolve_launch_spec(Q36, cfg, 18088, engine_override="strata", speculative=enabled)
        options = spec.resolved_options
        assert options["drafting_request"] == ("auto" if enabled else "off")
        assert spec.command[spec.command.index("--drafting")+1] == options["drafting_request"]
        assert "KV 由引擎管理" in options["plan_summary"]
        assert options["actual_backend"] == "Strata"


@pytest.mark.parametrize("separator", ["-", " ", "_"])
def test_flash_next_display_name_uses_strata_when_supported(rig, separator):
    cfg, _ = rig
    model = dict(Q36, name="Qwen3.8 Flash" + separator + "Next · 125B", architecture="qwen4exp", quant="Q2_0")
    assert_route(cfg, model, "auto", "compress_core")
    dense = dict(model, architecture="qwen35", is_moe=False)
    assert_route(cfg, dense, "auto", "native_cuda_core")


def test_apple_memory_tier_auto_kv_matches_preview(rig, tmp_path, monkeypatch):
    cfg, bins = rig
    monkeypatch.setenv("COSMICVLLM_EDITION", "macos")
    binary = tmp_path / "rapid-mlx"
    binary.touch()
    bins["cosmic_mlx"] = str(binary)
    model = dict(Q36, format="mlx", name="Qwen", architecture="qwen3")
    spec = a.resolve_launch_spec(model, cfg, 18088, engine_override="cosmic_universe", kv_cache="auto")
    assert spec.command[spec.command.index("--kv-cache-dtype")+1] == "int4"
