"""Cold, warm and failed GPU inventory probes with deterministic OS responses."""
import subprocess
from types import SimpleNamespace
from unittest import mock

import pytest

from cosmicvllm import hardware as hw


def _pci(device, slot="04:00.0"):
    return f"0000:{slot} 3D controller [0302]: NVIDIA Corporation Device [10de:{device}]"


def _smi(device, slot="04:00.0", index=0, driver="580.196.07"):
    return (f"{index}, NVIDIA GPU, {driver}, 0x{device}10DE, 1024, 12288, 11264, 2, "
            f"38, 23, 220, 4, 8, 00000000:{slot}, GPU-{slot}")


@pytest.fixture
def probe(monkeypatch):
    # Keep caches, subprocesses and system probes local to this test.
    state = SimpleNamespace(pci=_pci("2786"), smi=_smi("2786"), header="CUDA Version: 13.0",
                            kernel=None, calls=[])
    monkeypatch.setattr(hw, "_CACHE", {"ts": 0.0, "data": None})
    monkeypatch.setattr(hw, "_LAST_GPU_CACHE", {"ts": 0.0, "gpus": [], "cuda_ver": None})
    monkeypatch.setattr(hw, "_BUS_CACHE", (0.0, [], False))
    monkeypatch.setattr(hw, "_NVSMI_COOLDOWN_UNTIL", 0.0)
    monkeypatch.setattr(hw, "_NVSMI_DEGRADED", False)
    monkeypatch.setattr(hw, "_resolve_nvidia_smi", lambda: "nvidia-smi")
    monkeypatch.setattr(hw, "_kernel_flavor", lambda: state.kernel)
    monkeypatch.setattr(hw, "_linux_proc_driver_version", lambda: None)
    monkeypatch.setattr(hw, "query_disks", lambda paths: [])
    monkeypatch.setattr(hw, "query_ram", lambda: {"total_gib": 64.0})
    monkeypatch.setattr(hw, "query_cpu_model", lambda: "test")
    monkeypatch.setattr(hw, "platform", SimpleNamespace(
        system=lambda: "Linux", node=lambda: "test", release=lambda: "test", machine=lambda: "x86_64"))
    monkeypatch.setattr(hw, "os", SimpleNamespace(name="posix", path=hw.os.path, sep="/", cpu_count=lambda: 8))

    def run(cmd, **kwargs):
        assert cmd[0] in ("lspci", "nvidia-smi")
        kind = "pci" if cmd[0] == "lspci" else ("smi" if len(cmd) > 1 else "header")
        state.calls.append(kind)
        value = getattr(state, kind)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(hw.subprocess, "check_output", run)
    return state


def test_force_replaces_both_caches_and_discards_old_model(probe):
    first = hw.get_hardware_snapshot()
    assert hw.get_hardware_snapshot() is first
    probe.pci, probe.smi = _pci("2B85"), _smi("2B85")
    second = hw.get_hardware_snapshot(force=True)
    assert probe.calls.count("pci") == probe.calls.count("smi") == 2
    assert second["gpu_inventory_complete"] and second["gpu_count"] == 1
    assert second["gpus"][0]["device_hex"] == "2B85"
    assert second["hyper_core_target"] == "rtx5090"
    assert first["gpus"][0]["device_hex"] == "2786"


@pytest.mark.parametrize("failure", [
    subprocess.TimeoutExpired("nvidia-smi", 6), subprocess.CalledProcessError(15, "nvidia-smi"),
    OSError("driver error"), "invalid record",
])
def test_probe_failure_never_resurrects_prior_gpu(probe, failure):
    assert hw.get_hardware_snapshot()["compute_gpu_count"] == 1
    probe.pci, probe.smi = _pci("1DB1"), failure
    failed = hw.get_hardware_snapshot(force=True)
    assert failed["gpu_driver_degraded"] and not failed["gpu_inventory_complete"]
    assert not failed["gpus"] and not failed["cuda_version"] and not failed["driver_version"]
    assert failed["total_vram_gib"] == 0 and not failed["hyper_core_target"]
    assert [g["device_hex"] for g in failed["bare_gpus"]] == ["1DB1"]
    assert not hw.query_gpus()[0]
    probe.smi = _smi("1DB1")
    recovered = hw.get_hardware_snapshot(force=True)
    assert recovered["gpu_inventory_complete"] and recovered["hyper_core_target"] == "v100"


def test_pci_failure_clears_old_physical_list(probe, monkeypatch):
    probe.pci += "\n" + _pci("1DB1", "06:00.0")
    assert hw.get_hardware_snapshot()["gpu_count"] == 2
    probe.pci = subprocess.TimeoutExpired("lspci", 4)
    monkeypatch.setattr(hw, "_sysfs_nvidia_boards", mock.Mock(side_effect=PermissionError))
    snap = hw.get_hardware_snapshot(force=True)
    assert snap["gpu_count"] == 1 and snap["compute_gpu_count"] == 1
    assert not snap["gpu_inventory_complete"] and not snap["has_volta_gpu"]


def test_slot_conflict_excludes_stale_compute_device(probe):
    probe.pci = _pci("1DB1")
    snap = hw.get_hardware_snapshot(force=True)
    assert not snap["gpu_inventory_complete"] and not snap["gpus"]
    assert not snap["hyper_core_target"] and not snap["cuda_version"]
    assert snap["gpu_count"] == 1 and snap["unavailable_gpus"][0]["device_hex"] == "1DB1"


@pytest.mark.parametrize("no_binary", [True, False])
def test_undriven_cards_still_complete(probe, monkeypatch, no_binary):
    probe.pci += "\n" + _pci("1DB1", "06:00.0")
    if no_binary:
        monkeypatch.setattr(hw, "_resolve_nvidia_smi", lambda: None)
    else:
        probe.smi = subprocess.CalledProcessError(9, "nvidia-smi")
    snap = hw.get_hardware_snapshot(force=True)
    assert snap["gpu_inventory_complete"] and not snap["driver_installed"]
    assert len(snap["unavailable_gpus"]) == 2 and not snap["hyper_core_target"]


def test_best_available_hyper_core_only(probe):
    probe.pci = _pci("1DB1") + "\n" + _pci("2B85", "06:00.0")
    probe.smi = _smi("1DB1")
    one = hw.get_hardware_snapshot(force=True)
    assert one["hyper_core_target"] == "v100" and one["total_vram_gib"] == 12
    probe.smi += "\n" + _smi("2B85", "06:00.0", 1)
    both = hw.get_hardware_snapshot(force=True)
    assert both["gpu_inventory_complete"] and both["hyper_core_target"] == "rtx5090"
    assert both["compute_gpu_count"] == 2 and both["total_vram_gib"] == 24


@pytest.mark.parametrize("kernel,driver,ok", [
    ("open", "580.196.07", False), ("proprietary", "580.196.07", True),
    ("proprietary", "581.00", False), ("proprietary", "575.12", False),
])
def test_volta_compatibility(probe, kernel, driver, ok):
    probe.kernel, probe.pci, probe.smi = kernel, _pci("1DB1"), _smi("1DB1", driver=driver)
    snap = hw.get_hardware_snapshot(force=True)
    assert snap["nvidia_kernel_flavor"] == kernel and snap["volta_driver_ok"] is ok


def test_windows_pnp_includes_undriven_graphics_only(monkeypatch):
    pnp = r"""Microsoft Basic Display Adapter|PCI\VEN_10DE&DEV_2786\A|Display|PCI\CC_0300
Controlleur video|PCI\VEN_10DE&DEV_1DB1\B||PCI\VEN_10DE&CC_030200
Controlleur video|PCI\VEN_10DE&DEV_1DB1\B||PCI\CC_0302
|PCI\VEN_10DE&DEV_1DB1\C||PCI\CC_0302
NVIDIA High Definition Audio|PCI\VEN_10DE&DEV_22BB\D|MEDIA|PCI\CC_0403
Intel Graphics|PCI\VEN_8086&DEV_1234\E|Display|PCI\CC_0300"""
    runner = mock.Mock(return_value=pnp)
    monkeypatch.setattr(hw.subprocess, "check_output", runner)
    cards = hw._windows_nvidia_boards()
    assert "Win32_PnPEntity" in runner.call_args.args[0][-1]
    assert [g["device_hex"] for g in cards] == ["2786", "1DB1", "1DB1"]
    assert cards[1]["volta_revive_supported"]


def test_linux_without_lspci(probe, tmp_path, monkeypatch):
    for slot, vendor, kind in [("04:00.0", "10de", "030200"), ("04:00.1", "10de", "040300"),
                               ("05:00.0", "8086", "030000")]:
        folder = tmp_path / ("0000:" + slot)
        folder.mkdir()
        for name, value in [("vendor", vendor), ("class", kind), ("device", "2786")]:
            (folder / name).write_text("0x" + value + "\n")
    monkeypatch.setattr(hw, "Path", lambda _: tmp_path)
    probe.pci = FileNotFoundError()
    snap = hw.get_hardware_snapshot(force=True)
    assert snap["gpu_inventory_complete"] and snap["gpu_count"] == 1
    assert snap["bare_gpus"][0]["pci_bus_id"] == "0000:04:00.0"


@pytest.mark.parametrize("version,flavor", [
    ("NVIDIA UNIX Open Kernel Module for x86_64 580.1", "open"),
    ("NVIDIA UNIX x86_64 Kernel Module 580.1", "proprietary"),
    ("unknown", None),
])
def test_kernel_flavor(version, flavor, monkeypatch):
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    with mock.patch("builtins.open", mock.mock_open(read_data=version)):
        assert hw._kernel_flavor() == flavor


def test_same_model_replacement_gets_new_uuid(probe):
    original = hw.get_hardware_snapshot()
    probe.smi = probe.smi.replace("GPU-04:00.0", "GPU-new-board")
    updated = hw.get_hardware_snapshot(force=True)
    assert original["gpus"][0]["gpu_uuid"] != updated["gpus"][0]["gpu_uuid"]
    assert updated["gpu_inventory_complete"] and updated["gpus"][0]["gpu_uuid"] == "GPU-new-board"


def test_duplicate_identity_never_doubles_budget(probe):
    probe.pci += "\n" + _pci("2786", "06:00.0")
    probe.smi += "\n" + _smi("2786", "06:00.0", 1).replace("GPU-06:00.0", "GPU-04:00.0")
    snap = hw.get_hardware_snapshot(force=True)
    assert not snap["gpu_inventory_complete"] and not snap["volta_driver_ok"]
    assert snap["gpu_count"] == 2 and snap["compute_gpu_count"] == 1
    assert snap["total_vram_gib"] == 12


def test_header_timeout_does_not_reuse_previous_cuda_version(probe):
    assert hw.get_hardware_snapshot()["cuda_version"] == "13.0"
    probe.header = subprocess.TimeoutExpired("nvidia-smi", 5)
    probe.pci, probe.smi = _pci("2B85"), _smi("2B85")
    snap = hw.get_hardware_snapshot(force=True)
    assert snap["cuda_version"] is None and not snap["gpu_inventory_complete"]
    assert [gpu["device_hex"] for gpu in snap["gpus"]] == ["2B85"]


def test_malformed_bus_is_incomplete(probe):
    probe.pci = "0000:04:00.0 NVIDIA Corporation Device [10de:2786]"
    probe.smi = subprocess.CalledProcessError(9, "nvidia-smi")
    snap = hw.get_hardware_snapshot(force=True)
    assert not snap["gpu_inventory_complete"]


def test_installed_module_without_working_smi_does_not_admit_a_gpu(probe, monkeypatch):
    from cosmicvllm.drivers import driver_ready

    monkeypatch.setattr(hw, "_linux_proc_driver_version", lambda: "580.196.07")
    probe.smi = subprocess.CalledProcessError(9, "nvidia-smi")
    snap = hw.get_hardware_snapshot(force=True)
    assert snap["driver_installed"] and snap["driver_version"] == "580.196.07"
    assert len(snap["unavailable_gpus"]) == 1 and not snap["gpus"]
    assert not driver_ready(snap, "linux")
    assert not snap["hyper_core_target"]
