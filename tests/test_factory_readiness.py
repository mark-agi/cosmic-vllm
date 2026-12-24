from io import BytesIO

import pytest

from cosmicvllm import supervisor
from cosmicvllm.engines.adapters import EngineLaunchSpec, _configure_turbo_cuda_linker


@pytest.mark.parametrize("body,expected", [
    (b'{"status":"loading","progress":{"done_bytes":0}}', "loading"),
    (b'{"status":"ok"}', "ok"),
    (b'{"status":"failed"}', "unreachable"),
    (b'{"ready":false}', "unreachable"),
    (b'{"status":"load', "unreachable"),
    (b'', "ok"),  # vLLM
])
def test_json_health_over_http_200(monkeypatch, body, expected):
    response = BytesIO(body)
    response.status = 200
    monkeypatch.setattr(supervisor.urllib.request, "urlopen", lambda *a, **kw: response)
    assert supervisor._probe_http_health("http://127.0.0.1") == expected


@pytest.mark.parametrize("driver,backend", [
    ("native_cuda_core", "Cosmic 原生推理核"), ("compress_core", "Cosmic 均衡引擎"),
    ("turbo_core", "Cosmic 极速引擎"), ("universe_core", "Cosmic 压缩引擎"),
])
def test_actual_backend_visible_independent_of_mode(driver, backend):
    spec = EngineLaunchSpec("cosmic_turbo", driver, ["example"])
    slot = supervisor.ModelSlot("s", spec, {}, "max_speed")
    data = slot.to_dict(is_primary=True)
    assert data["engine_id"] == "cosmic_turbo"
    assert data["backend_name"] == backend
    assert backend in data["engine_label"]


def test_private_cuda_linker_isolated_and_repeatable(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cuda = tmp_path / "cu13"
    runtime = cuda / "lib/libcudart.so.13"
    runtime.parent.mkdir(parents=True)
    runtime.touch()
    for _ in range(2):
        env = {"LIBRARY_PATH": "/existing"}
        _configure_turbo_cuda_linker(cuda, env)
        libs, old = env["LIBRARY_PATH"].split(":")
        assert old == "/existing"
        link = tmp_path / libs / "libcudart.so"
        assert link.resolve() == runtime
        assert env["TVM_FFI_CACHE_DIR"].endswith("/tvm-ffi")
    link.unlink()
    link.write_text("unrelated")
    with pytest.raises(RuntimeError):
        _configure_turbo_cuda_linker(cuda, {})
    assert link.read_text() == "unrelated"


def test_leave_complete_or_missing_toolkit_untouched(tmp_path):
    cuda = tmp_path / "cu13"
    env = {}
    _configure_turbo_cuda_linker(cuda, env)
    assert not env
    (cuda / "lib64").mkdir(parents=True)
    (cuda / "lib64/libcudart.so").touch()
    _configure_turbo_cuda_linker(cuda, env)
    assert not env


def test_manual_host_split_cannot_be_reported_as_full_gpu():
    from cosmicvllm.engines.adapters import plan_auto_offload
    params = dict(model={"size_gib": 4.5, "block_count": 28}, engine_id="standard", ctx=8192,
                  total_vram_gib=20, free_vram_gib=19)
    full = plan_auto_offload(**params, engine_config={"n_gpu_layers": 99})
    half = plan_auto_offload(**params, engine_config={"n_gpu_layers": 14})
    assert full["offload_mode"] == "full_gpu" and not full["manual_layer_limit"]
    assert half["offload_mode"] == "dense_split" and half["manual_layer_limit"]
    assert half["ram_est_gib"] > full["ram_est_gib"]
    assert "14/29" in half["summary"] and "CPU" in half["warning"]
    small = plan_auto_offload(**dict(params, free_vram_gib=4), engine_config={"n_gpu_layers": 14})
    assert not small["manual_layer_limit"] and small["n_gpu_layers"] <= 14


def test_plan_and_load_preserve_native_context_sentinel(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # simulated RTX 4070
    import json
    from unittest.mock import Mock
    from fastapi.testclient import TestClient
    from cosmicvllm import api
    (tmp_path / "config.json").write_text(json.dumps({"cosmic_account": {"logged_in": True}, "auto_bind_cloud": False}))
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **kw: {"gpus": [
        {"index": 0, "name": "RTX 4070", "vram_total_mib": 12288, "vram_free_mib": 11500}]})
    monkeypatch.setattr(api, "scan_library", lambda *a: [{"id": "q", "max_context": 262144}])
    preview = Mock(return_value={"available": True})
    launch = Mock(return_value={"ok": True})
    monkeypatch.setattr(api, "preview_load_plan", preview)
    monkeypatch.setattr(api.RuntimeSupervisor, "load", launch)
    monkeypatch.setattr(api.RuntimeSupervisor, "status", lambda self: {"status":"idle"})
    client = TestClient(api.create_app(tmp_path), client=("127.0.0.1", 50000))
    for op in ["plan", "load"]:
        res = client.post("/api/runtime/" + op, json={"model_id":"q","context_length":0})
        assert res.status_code == 200, res.text
    assert preview.call_args.kwargs["context_length"] == launch.call_args.kwargs["context_length"] == 0
