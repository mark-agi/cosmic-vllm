"""Volta regressions from the 4.1.1 launcher and mixed GPU deployments."""
from pathlib import Path

import pytest

from cosmicvllm import supervisor
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters as a
from cosmicvllm.runtimes import _STRATA_RELEASE

RTX = dict(index=0, name="RTX 4070", gpu_uuid="GPU-a", vram_total_mib=12288, vram_free_mib=11264)
V100 = dict(index=1, name="Tesla V100-PCIE-32GB", gpu_uuid="GPU-b", vram_total_mib=32768, vram_free_mib=32000)
Q36 = dict(name="Qwen3.6-35B-A3B-UD-Q4_K_XL", path="Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
           architecture="qwen35moe", size_gib=21.3, format="gguf", is_moe=True, host_cards=[RTX, V100],
           host_gpu_name=RTX["name"], host_has_volta_gpu=False, host_vram_gib=44, host_free_vram_gib=42,
           explicit_gpu_ids=True)


@pytest.fixture
def config(monkeypatch, tmp_path):
    monkeypatch.setenv("COSMICVLLM_EDITION", "linux")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cfg = CosmicConfig()
    bins = dict(freetoken=None, kt=None, strata=None, llamacpp="llama-server", vllm_python=None)
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: bins)
    def installed(_):
        return [dict(id=key, available=bool(bins.get(path)), formats=["gguf", "safetensors"])
                for key, path in (("standard", "llamacpp"), ("cosmic_turbo", "freetoken"),
                                  ("cosmic_compress", "strata"), ("cosmic_universe", "strata"),
                                  ("vllm", "vllm_python"))]
    monkeypatch.setattr(a, "detect_all_engines", installed)
    monkeypatch.setattr(a, "gguf_core_ready", lambda path: bool(path))
    monkeypatch.setattr(a, "get_install_states", lambda: {})
    monkeypatch.setattr(a, "probe_llama_server_caps", lambda _: {"--split-mode", "--tensor-split"})
    monkeypatch.setattr(a, "supports_parallel_switch", lambda *_: True)
    return cfg


def test_missing_turbo_no_native_disguise(config):
    with pytest.raises(RuntimeError, match="未安装"):
        a.resolve_launch_spec(Q36, config, 18080, engine_override="cosmic_turbo")
    plan = a.preview_load_plan(Q36, config, {"gpus": [RTX, V100], "total_vram_gib": 44},
                               engine_override="cosmic_turbo")
    assert plan["available"] is False and "未安装" in plan["launch_error"]
    with pytest.raises(RuntimeError, match="V100"):
        a.resolve_launch_spec(Q36, config, 18080, engine_override="auto")
    spec = a.resolve_launch_spec(Q36, config, 18080, engine_override="standard")
    assert (spec.engine_id, spec.internal_driver) == ("standard", "native_cuda_core")
    assert spec.resolved_options["heterogeneous_gpus"] and "--tensor-split" in spec.command
    assert "--dtype" not in spec.command and "--attention-backend" not in spec.command


def test_volta_guards_follow_selected_cards(config):
    config.resolved_binaries()["freetoken"] = "ft"
    with pytest.raises(ValueError, match="V100"):
        a.resolve_launch_spec(Q36, config, 18080, engine_override="cosmic_turbo")
    with pytest.raises(RuntimeError, match="Volta"):
        a.resolve_launch_spec(Q36, config, 18080)
    assert a.resolve_launch_spec(Q36, config, 18080, engine_override="standard").engine_id == "standard"
    rtx_only = dict(Q36, host_has_volta_gpu=True, host_cards=[RTX])
    assert not a._uses_volta(rtx_only)
    assert a.resolve_launch_spec(rtx_only, config, 18080, engine_override="cosmic_turbo").engine_id == "cosmic_turbo"


def test_strata_components_q36_mixed_cards_and_windows_profiles(config, tmp_path, monkeypatch):
    monkeypatch.setenv("COSMICVLLM_EDITION", "windows")
    release = tmp_path / "components" / "engine" / _STRATA_RELEASE
    release.mkdir(parents=True)
    (release / "engine-component.json").touch()
    controller = tmp_path / "control" / "strata.py"
    controller.parent.mkdir()
    controller.touch()
    config.resolved_binaries().update(strata=str(controller), kt="wrong-for-windows", freetoken="ft")
    normal = a.resolve_launch_spec(Q36, config, 18080, context_length=4096)
    compact = a.resolve_launch_spec(Q36, config, 18080, context_length=4096, engine_override="cosmic_universe")
    assert normal.engine_id == "cosmic_compress" and compact.engine_id == "cosmic_universe"
    assert "prefill=512" in compact.command and "prefill=512" not in normal.command
    for spec in (normal, compact):
        cmd = spec.command
        assert spec.internal_driver == "compress_core"
        assert cmd[cmd.index("--context") + 1] == "4k"
        assert cmd[cmd.index("--kv") + 1] == "fp16"
        assert cmd[cmd.index("--gpu") + 1] == "0,1"
        assert "STRATA_Q36_BLAS_F32=1" in cmd
        assert spec.env["STRATA_I8_SM70"] == "0"
        assert Path(spec.env["STRATA_COMPONENTS_DIR"]) == tmp_path / "components"


def test_unsupported_strata_never_displaces_working_native_core(config):
    config.resolved_binaries()["strata"] = "strata"
    for model in (dict(Q36, name="Qwen3.6-27B-Q4_K_M", architecture="qwen35", path="27b.gguf", is_moe=False),
                  dict(Q36, name="Qwen3.6-35B-A3B-UD-Q2_K_XL", path="other.gguf"),
                  dict(Q36, host_cards=[RTX, V100, dict(V100, index=2, gpu_uuid="GPU-c")])):
        with pytest.raises(ValueError, match="不支持|只支持"):
            a.resolve_launch_spec(model, config, 18080, engine_override="cosmic_compress")
        with pytest.raises(RuntimeError, match="V100"):
            a.resolve_launch_spec(model, config, 18080, engine_override="auto")
        assert a.resolve_launch_spec(model, config, 18080, engine_override="standard").engine_id == "standard"


def test_volta_vllm_precision_and_attention_normalization(config, monkeypatch):
    spec = a.EngineLaunchSpec(engine_id="vllm", internal_driver="vllm_core",
        command=["python", "--dtype", "auto", "--dtype=bfloat16", "--kv_cache_dtype=fp8",
                 "--attention-backend", "FLASH_ATTN", "--quantization=awq_marlin",
                 "--attention-config.backend=FLASH_ATTN", "--no-enforce-eager", "--seed", "23"],
        env={"VLLM_ATTENTION_BACKEND": "FLASHINFER"}, resolved_options={"enforce_eager": False})
    spec = a._maybe_wrap_volta_vf(spec, config, {}, Q36)
    assert spec.command == ["python", "--seed", "23", "--dtype", "float16", "--enforce-eager"]
    assert spec.env["VLLM_ATTENTION_BACKEND"] == "XFORMERS"
    assert spec.env["VLLM_USE_TRITON_FLASH_ATTN"] == "0"
    assert spec.env["NCCL_P2P_DISABLE"] == "1"
    assert spec.resolved_options["kv_cache_dtype"] == "auto"
    assert spec.resolved_options["dtype"] == "float16"


@pytest.mark.parametrize("error, expected", [
    ("error: invalid argument: --dtype", "启动参数"),
    ("CUDA error: no kernel image is available for execution on the device (sm_70)", "算力"),
    ("RuntimeError: CUDA out of memory", "显存不足"),
    ("NCCL error: system failure", "多卡"),
    ("ModuleNotFoundError: No module named xformers", "依赖"),
    ("RuntimeError: BF16 is not supported on this GPU", "当前显卡"),
    ("failed to load model: invalid GGUF", "模型权重"),
])
def test_failure_ignores_generated_sm70_plan(error, expected):
    lines = ["[00:00] 自动显存/内存规划: Windows V100 (sm_70) FP16 稳定优化已启用",
             "[00:00] 运行参数: {'flash_attn': 'on', 'tensor_parallel': 2}", error]
    diagnosis, tail = supervisor.diagnose_load_failure(lines, 1)
    assert expected in diagnosis and "V100" not in diagnosis and error in tail


def test_missing_binary_does_not_leave_a_loading_slot(config, tmp_path, monkeypatch):
    spec = a.EngineLaunchSpec(engine_id="standard", internal_driver="native_cuda_core",
                              command=[str(tmp_path / "does-not-exist")])
    monkeypatch.setattr(supervisor, "resolve_launch_spec", lambda **_: spec)
    runtime = supervisor.RuntimeSupervisor(lambda: config)
    with pytest.raises(RuntimeError, match="进程无法启动"):
        runtime.load(dict(Q36, id="missing-executable"))
    status = runtime.status()
    assert status["status"] == "error" and not status["verified_ready"]
    assert "进程无法启动" in status["error"]
