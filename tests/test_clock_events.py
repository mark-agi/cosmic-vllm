import subprocess

import pytest
from cosmicvllm import hardware as hw


def row(index=0, name="Tesla V100-PCIE-32GB", flags="1380, Not Active, Not Active, Not Active", temp=60):
    fields = (f"{index}, {name}, 550.1, 0x1DB610DE, 1, 32768, 32767, 40, "
              f"{temp}, 164, 250, 3, 16, 00000000:{index + 1:02x}:00.0, GPU-{index}")
    return fields + (", " + flags if flags else "")


@pytest.mark.parametrize("flags,thermal,power,clock", [
    ("1380, Active, Not Active, Not Active", True, False, 1380),
    ("1215, Not Active, Active, Active", True, True, 1215),
    ("0, N/A, Active, N/A", True, None, None),
    ("nan, Active, N/A, Active", True, True, None),
    ("900, Not Active, Not Active, Active", False, True, 900),
    ("[N/A], Not Active, Not Active, Not Active", False, False, None),
    ("infinity, [Not Supported], Not Active, [N/A]", None, None, None),
    ("-1, Not Active, --, N/A", None, None, None),
    ("20500, not active, NOT ACTIVE, Not Active", False, False, None),
    ("900, Not active, unexpected, Not Active", None, False, 900),
])
def test_clocks_require_driver_evidence(flags, thermal, power, clock):
    gpu = hw._parse_gpu_rows(row(flags=flags, temp=88), 15)[0]
    assert gpu["thermal_slowdown"] is thermal
    assert gpu["sw_power_cap"] is power
    assert gpu["sm_clock_mhz"] == clock


def test_mixed_board_flags_are_never_reused():
    rows = hw._parse_gpu_rows("\n".join([
        row(0, flags="1215, Active, N/A, Not Active"),
        row(1, "NVIDIA GeForce RTX 4070"),
        row(2, "Older Driver Board", ""),
    ]), 15)
    assert len(rows) == 3
    assert [x.get("thermal_slowdown") for x in rows] == [True, False, None]
    assert rows[1]["sm_clock_mhz"] == 1380
    assert not hw._parse_gpu_rows(row(flags="123, Active"),15)


@pytest.mark.parametrize("bad_formats", [0,1,2])
def test_clock_negotiation_keeps_the_inventory(monkeypatch, bad_formats):
    logs = []
    clock = [100.]
    def fake(argv, **opts):
        assert opts["timeout"] <= 6
        if len(argv) == 1:
            return "CUDA UMD Version: 12.7"
        key = argv[1]
        logs.append(key)
        modern = "clocks_event_reasons." in key
        legacy = "clocks_throttle_reasons." in key
        if (modern and bad_formats >= 1) or (legacy and bad_formats >= 2):
            raise subprocess.CalledProcessError(2, argv)
        return row() + "\n" + row(1, "RTX 4070") if modern or legacy else row(flags="") + "\n" + row(1, "RTX 4070", "")
    monkeypatch.setattr(hw, "_resolve_nvidia_smi", lambda:"test-smi")
    monkeypatch.setattr(hw.platform, "system", lambda:"Linux")
    monkeypatch.setattr(hw, "_SMI_DIALECT", None)
    monkeypatch.setattr(hw, "_LAST_GPU_CACHE", dict(hw._LAST_GPU_CACHE))
    monkeypatch.setattr(hw, "_NVSMI_COOLDOWN_UNTIL", 0.)
    monkeypatch.setattr(hw, "_NVSMI_DEGRADED", False)
    from types import SimpleNamespace
    monkeypatch.setattr(hw, "time", SimpleNamespace(time=lambda:clock[0],monotonic=lambda:clock[0]))
    monkeypatch.setattr(hw.subprocess, "check_output", fake)
    for i in range(2):
        gpus, cuda = hw.query_gpus(force=True)
        assert len(gpus) == 2 and cuda == "12.7"
        assert gpus[1]["name"] == "RTX 4070"
        assert gpus[1].get("thermal_slowdown") is (None if bad_formats==2 else False)
        assert not hw._NVSMI_DEGRADED
        assert len(logs) == bad_formats + i + 1
    clock[0] += 95
    hw.query_gpus(force=True)
    assert len(logs) == 2*bad_formats + 3
    assert all("memory.free" in x and "pci.bus_id" in x for x in logs)


@pytest.mark.parametrize("code", [9,15])
def test_hardware_failure_does_not_probe_legacy_names(monkeypatch,code):
    calls = []
    def fake(argv, **_):
        calls.append(argv)
        raise subprocess.CalledProcessError(code,argv)
    monkeypatch.setattr(hw,"_SMI_DIALECT",None)
    monkeypatch.setattr(hw.subprocess, "check_output", fake)
    with pytest.raises(subprocess.CalledProcessError):
        hw._query_gpu_table("test", ["index"])
    assert len(calls) == 1

