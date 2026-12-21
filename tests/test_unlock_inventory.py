"""PCI recipe eligibility is distinct from driver or module readiness."""

import pytest

from cosmicvllm import hardware


# Independent transcription of the pinned upstream cards[] table in hardware.py.
BY_FAMILY = {
    "TU102": "1E03 1E04 1E07 1E2D 1E2E",
    "TU104": "1E81 1E82 1E84 1E87 1E89 1EC2 1EC7",
    "TU106": "1F02 1F03 1F06 1F07 1F08 1F42 1F47",
    "GA102": "2200 2203 2204 2205 2206 2207 2208 220A 220D 2216 222B 222F",
    "GA103": "2414",
    "GA104": ("2480 2482 2483 2484 2486 2487 2488 2489 248A 248C 248D 248E "
              "249C 249D 249F 24A0 24A4 24AC 24AD 24AF 24BF 24C0 24C7 24C8 "
              "24C9 24DC 24DD 24DF 24E0"),
    "GA106": "2501 2503 2504 2505 2507 2508 2509 252F 2544",
    "AD102": "2684 2685 2689",
    "AD103": "2702 2704 2705 2709 2757",
    "AD104": "2782 2783 2786",
    "AD106": "2803 2805",
    "AD107": "2882 28A0 28E0 28E1",
}
EXPECTED = {device: family for family, ids in BY_FAMILY.items() for device in ids.split()}
STABLE_RTX30 = set(
    "2203 2204 2205 2206 2207 2208 220A 2216 2414 2482 2484 2486 2487 2488 2489 "
    "248C 248D 248E 249C 249D 24A0 24C7 24C8 24C9 24DC 24DD 24E0 2501 2503 2504 "
    "2507 2508 2509 2544".split()
)


def test_inventory_has_exact_upstream_recipe_set():
    assert len(EXPECTED) == 87
    assert hardware.GPU_UNLOCK_SUPPORTED_IDS.keys() == EXPECTED.keys()


def _both_probes(device, name="NVIDIA GPU"):
    bare = hardware._physical_board(0, device)
    row = f"0,{name},580.100,0x{device.lower()}10de,10,8192,8182,0,33,10,125,4,16,00000000:01:00.0,GPU-test"
    active, = hardware._parse_gpu_rows(row, 15)
    assert active["name"] == name
    return bare, active


@pytest.mark.parametrize("device,family", EXPECTED.items())
def test_bare_and_driver_inventory_agree_on_recipe_and_tier(device, family):
    expected = "Stable" if device in STABLE_RTX30 else "Experimental"
    for board in _both_probes(device):
        assert board["device_hex"] == device
        assert board["gpu_unlock_supported"] is True
        assert board["gpu_unlock_family"] == family
        assert board["gpu_unlock_status"] == expected
        assert not board["volta_revive_supported"]


@pytest.mark.parametrize("device", ["2200", "220D", "222B", "2480", "248A", "24AC", "2505"])
def test_ambiguous_pci_id_does_not_invent_a_geforce_model(device):
    assert hardware._physical_board(0, device)["name"] == "NVIDIA " + EXPECTED[device]


@pytest.mark.parametrize("device,name", [
    ("1DB6", "Tesla V100 PCIe 32GB"), ("1DF6", "Tesla V100S"),
    ("2B85", "NVIDIA GeForce RTX 5090"), ("2C02", "NVIDIA GeForce RTX 5080"),
    ("1E02", "TITAN RTX"), ("FFFF", "NVIDIA GeForce RTX 3080"),
])
def test_unlisted_ids_never_qualify_by_display_name(device, name):
    for board in _both_probes(device, name):
        assert not board["gpu_unlock_supported"]
        assert board["gpu_unlock_family"] is None
        assert board["gpu_unlock_status"] == "Unsupported"
        assert board["volta_revive_supported"] == name.startswith("Tesla V100")
