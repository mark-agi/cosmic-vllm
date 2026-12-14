"""Physical GPU affinity across driver re-enumeration and application restarts."""
import json
import os
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from cosmicvllm import api, supervisor
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters
from cosmicvllm.parallel import auto_gpu_order, gpu_bindings, launch_cards, restore_gpu_ids, selected_hardware


A = dict(index=0, gpu_uuid="GPU-a", pci_bus_id="0000:04:00.0", device_hex="2786")
B = dict(index=1, gpu_uuid="GPU-b", pci_bus_id="0000:06:00.0", device_hex="1DB1")


@pytest.fixture(autouse=True)
def unmasked(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def saved(cards, ids):
    hw = selected_hardware({"gpus": cards}, ids)
    return {"gpu_ids": ids, "gpu_bindings": gpu_bindings(hw, ids)}


@pytest.mark.parametrize("selection", [None, "", " "])
def test_automatic_placement_remains_unpinned(selection):
    last = saved([A], selection)
    assert not last["gpu_bindings"]
    assert restore_gpu_ids({"gpus": [B]}, last) is None


def test_mixed_uuid_and_slot_devices():
    no_uuid = dict(B, gpu_uuid="")
    last = saved([A, no_uuid], "1,0")
    cards = [dict(A, index=5, pci_bus_id="0000:08:00.0"), dict(no_uuid, index=2)]
    assert restore_gpu_ids({"gpus": cards}, last) == "2,5"
    assert restore_gpu_ids({"gpus": [A, B]}, last) == "1,0"
    with pytest.raises(ValueError):
        restore_gpu_ids({"gpus": [A, dict(B, device_hex="2684")]}, last)


@pytest.mark.parametrize("cards", [
    [dict(A, gpu_uuid="GPU-new")],  # Same slot, same model, different card.
    [dict(A, gpu_uuid="")],
    [A, dict(A, index=1)],
    [A, dict(B, index=0)],
    [],
])
def test_cannot_silently_retarget_explicit_pin(cards):
    with pytest.raises(ValueError):
        restore_gpu_ids({"gpus": cards, "bare_gpus": [A]}, saved([A], "0"))


def test_uncertain_identity_or_driver_inventory():
    with pytest.raises(ValueError, match="旧配置"):
        restore_gpu_ids({"gpus": [A]}, {"gpu_ids": "0"})
    with pytest.raises(ValueError, match="UUID"):
        restore_gpu_ids({"gpus": [A]}, saved([{"index": 0}], "0"))
    with pytest.raises(ValueError, match="驱动探测"):
        restore_gpu_ids({"gpus": [A], "gpu_driver_degraded": True}, saved([A], "0"))


def test_load_and_restart_resolve_pins_before_scanning(tmp_path, monkeypatch, caplog):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"cosmic_account": {"logged_in": True}, "auto_bind_cloud": False}))
    monkeypatch.setenv("COSMICVLLM_ALLOW_AUTO_RESTORE", "1")
    monkeypatch.delenv("COSMICVLLM_SKIP_AUTO_RESTORE", raising=False)
    snapshot = mock.Mock(return_value={"gpus": [A, B]})
    scan = mock.Mock(return_value=[{"id": "test-model"}])
    load = mock.Mock(return_value={"ok": True})
    monkeypatch.setattr(api, "get_hardware_snapshot", snapshot)
    monkeypatch.setattr(api, "scan_library", scan)
    monkeypatch.setattr(api.RuntimeSupervisor, "load", load)
    monkeypatch.setattr(api.RuntimeSupervisor, "status", lambda self: {"status": "idle"})
    client = TestClient(api.create_app(tmp_path), client=("127.0.0.1", 50000))
    response = client.post("/api/runtime/load", json={"model_id": "test-model", "gpu_ids": "1,0"})
    assert response.status_code == 200, response.text
    last = json.loads(config.read_text())["last_loaded_model"]
    assert last["gpu_ids"] == "1,0"
    assert last["gpu_bindings"] == [{"uuid": "gpu-b"}, {"uuid": "gpu-a"}]

    def restart(cards):
        snapshot.return_value = {"gpus": cards}
        scan.reset_mock()
        load.reset_mock()
        with mock.patch.object(api.threading, "Thread") as thread:
            api.create_app(tmp_path)
        worker = next(c.kwargs["target"] for c in thread.call_args_list
                      if c.kwargs.get("name") == "cosmic-auto-restore")
        with mock.patch.object(api.time, "sleep"):
            worker()
        assert json.loads(config.read_text())["last_loaded_model"] == last

    moved = [dict(A, index=1), dict(B, index=0)]
    restart(moved)
    assert load.call_args.kwargs["gpu_ids"] == "0,1"
    assert [g["gpu_uuid"] for g in load.call_args.kwargs["model"]["host_cards"]] == ["GPU-b", "GPU-a"]
    assert scan.call_args.args[1]["gpus"] == moved[::-1]
    restart([A, dict(B, gpu_uuid="GPU-c")])
    load.assert_not_called()
    scan.assert_not_called()
    assert "已更换" in caplog.text
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    restart(moved)
    load.assert_not_called()
    assert "不可计算" in caplog.text


SMALL = dict(A, name="small", vram_free_mib=8192, vram_total_mib=12288, utilization_pct=5)
LARGE = dict(B, name="large", vram_free_mib=16384, vram_total_mib=24576, utilization_pct=10)


def model_for(cards, ids=None):
    hw = selected_hardware({"gpus": cards}, ids)
    return {"format": "gguf", "id": "example", "name": "example", "path": "example.gguf",
            "host_cards": launch_cards(hw), "host_gpu_name": hw["gpus"][0]["name"],
            "size_gib": 6.5, "host_vram_gib": hw["total_vram_gib"],
            "host_free_vram_gib": hw["free_vram_gib"], "explicit_gpu_ids": bool(ids)}


@pytest.fixture
def runtime(monkeypatch):
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {"llamacpp": "llama-server"})
    monkeypatch.setattr(adapters, "pick_engine_for_model", lambda *args: "standard")
    monkeypatch.setattr(adapters, "probe_llama_server_caps", lambda _: {"--split-mode", "--tensor-split"})
    monkeypatch.setattr(supervisor, "_find_free_port", lambda *a, **kw: 18080)
    monkeypatch.setattr(supervisor.threading, "Thread", mock.Mock())
    popen = mock.Mock()
    popen.return_value.poll.return_value = None
    monkeypatch.setattr(supervisor.subprocess, "Popen", popen)
    return supervisor.RuntimeSupervisor(lambda: cfg), popen


def test_local_launch_priority_is_shared_by_weights_and_child_only(runtime):
    manager, popen = runtime
    model = model_for([SMALL, LARGE])
    result = manager.load(model, engine_override="standard")
    assert popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-b,GPU-a"
    assert popen.call_args.args[0][-2:] == ["--tensor-split", "15616,7424"]
    assert result["model"]["host_gpu_name"] == "large"
    assert model["host_gpu_name"] == "small" and "CUDA_VISIBLE_DEVICES" not in os.environ
    # A new snapshot may now show the previously selected GPU as busy. Keep it running.
    result2 = manager.load(model_for([SMALL, dict(LARGE, vram_free_mib=2000)]), keep_existing=True)
    assert result2["slot_id"] == result["slot_id"]
    assert popen.call_count == 1


def test_capacity_and_load_break_ties():
    same_free = dict(LARGE, vram_free_mib=8192, utilization_pct=5)
    assert auto_gpu_order(model_for([SMALL, same_free]), {})[0]["name"] == "large"
    busy = dict(same_free, utilization_pct=90)
    assert auto_gpu_order(model_for([busy, SMALL]), {})[0]["name"] == "small"


def test_manual_order_unchanged(runtime):
    manager, popen = runtime
    manager.load(model_for([SMALL, LARGE], "0,1"), gpu_ids="0,1")
    assert popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-a,GPU-b"
    assert popen.call_args.args[0][-2:] == ["--tensor-split", "7424,15616"]


@pytest.mark.parametrize("mask", ["GPU-a,GPU-b", "1,0"])
def test_preserve_mask_and_its_order(runtime, monkeypatch, mask):
    manager, popen = runtime
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    result = manager.load(model_for([LARGE, SMALL]))
    assert popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == mask
    if mask == "1,0":
        assert result["model"]["host_gpu_name"] == "large"
        assert "--tensor-split" not in popen.call_args.args[0]
    else:
        assert result["model"]["host_gpu_name"] == "small"
        assert popen.call_args.args[0][-2:] == ["--tensor-split", "7424,15616"]


@pytest.mark.parametrize("cards", [[SMALL], [SMALL, dict(LARGE, gpu_uuid="")],
                                    [SMALL, dict(LARGE, gpu_uuid="GPU-a")]])
def test_skip_single_card_or_uncertain_uuids(runtime, cards):
    manager, popen = runtime
    manager.load(model_for(cards))
    assert "CUDA_VISIBLE_DEVICES" not in popen.call_args.kwargs["env"]
    assert "--tensor-split" not in popen.call_args.args[0]


@pytest.mark.parametrize("options", [{"extra_args": "--main-gpu 0"}, {"pipeline_parallel_size": 2},
                                      {"distributed_executor_backend": "ray"}])
def test_external_placement_skips_ranking(options):
    assert auto_gpu_order(model_for([SMALL, LARGE]), options) is None


@pytest.mark.parametrize("engine,driver,options,expected", [
    ("vllm", "vllm_core", {"distributed_executor": "ray"}, None),
    ("vllm", "vllm_core", {"distributed_executor": "local"}, "GPU-b,GPU-a"),
    ("cosmic_turbo", "turbo_core", {}, "GPU-b,GPU-a"),
    ("cosmic_compress", "compress_core", {}, None),
    ("standard", "native_cuda_core", {"n_gpu_layers": 0}, None),
])
def test_only_rank_local_cuda_launches(runtime, monkeypatch, engine, driver, options, expected):
    manager, popen = runtime
    spec = adapters.EngineLaunchSpec(engine, driver, ["example"], resolved_options=options)
    monkeypatch.setattr(supervisor, "resolve_launch_spec", lambda **kw: spec)
    result = manager.load(model_for([SMALL, LARGE]))
    assert popen.call_args.kwargs["env"].get("CUDA_VISIBLE_DEVICES") == expected
    assert result["model"]["host_gpu_name"] == ("large" if expected else "small")


def test_incomplete_physical_probe_pauses_restore():
    with pytest.raises(ValueError, match="驱动探测异常"):
        restore_gpu_ids({"gpus": [A], "gpu_inventory_complete": False}, saved([A], "0"))
