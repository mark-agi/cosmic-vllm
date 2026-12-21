"""Inventory regressions use only simulated driver data; no host card is selected."""
import subprocess
from copy import deepcopy
from types import SimpleNamespace

import pytest

from cosmicvllm import parallel

CARDS = [
    dict(index=0, name="Tesla V100", gpu_uuid="GPU-aaaa1234", vram_total_mib=32768, vram_free_mib=32700),
    dict(index=1, name="GeForce RTX 4070", gpu_uuid="GPU-aaab1234", vram_total_mib=12288, vram_free_mib=11000),
]
HW = {"gpus": CARDS, "gpu_inventory_complete": True}


@pytest.mark.parametrize("mask,expected", [
    ("0,-1,1", [0]), ("1,99,0", [1]), ("-1,1", []), ("0,,1", [0]),
    ("GPU-aaa", []), ("GPU-aaab,GPU-aaaa", [1, 0]), ("GPU-aaaa1234,GPU-aaab1234", [0, 1]),
    ("GPU-zz,1", []), ("1,0", [1, 0]), ("GPU-aaab1234,1", []),
])
def test_restricted_order(monkeypatch, mask, expected):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    snapshot = deepcopy(HW)
    visible = parallel.selected_hardware(snapshot, None)
    assert [g["index"] for g in visible["gpus"]] == expected
    assert visible["free_vram_gib"] == round(sum(CARDS[i]["vram_free_mib"] for i in expected) / 1024, 2)
    for card in (0, 1):
        if card not in expected:
            with pytest.raises(ValueError):
                parallel.selected_hardware(snapshot, str(card))
    assert HW == snapshot


@pytest.mark.parametrize("extra", [{"gpu_inventory_complete": False}, {"gpu_driver_degraded": True},
                                    {"unavailable_gpus": [{"name": "not yet identified"}]}])
def test_short_id_requires_full_inventory(monkeypatch, extra):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaab")
    assert not parallel.selected_hardware({**HW, **extra}, None)["gpus"]


@pytest.mark.parametrize("free,budget", [(None, 0), (0, 0), (-1, 0), (700, 0), (768, 0),
                                         (769, 1), (968, 200), (16384, 11520)])
def test_budget_never_invents_capacity(free, budget):
    cards = [CARDS[0], dict(CARDS[1], vram_free_mib=free)]
    allocation = parallel.compute_heterogeneous_split(cards)
    assert allocation["tensor_split_mib"][1] == budget
    assert allocation["max_memory"]["1"] == f"{budget}MiB"
    assert bool(allocation["tensor_split_arg"]) == (budget > 0)
    if not budget:
        assert "不足或未知" in allocation["warnings"][0]


@pytest.mark.parametrize("out", [
    "", "0, GPU-aaaa1234, 24000", "1, GPU-aaab1234, 9000\n1, GPU-aaab1234, 9000",
    "1, GPU-cccc1234, 9000\n0, GPU-aaaa1234, 24100", "1, GPU-aaab1234, 0\n0, GPU-aaaa1234, 24100",
    "1, GPU-aaab1234, 9000\n2, GPU-aaaa1234, 24100", "1, GPU-aaab1234, N/A\n0, GPU-aaaa1234, 24100",
    "GPU has fallen off the bus", 1, "timeout", None,
])
def test_live_result_must_cover_every_card(monkeypatch, out):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr("cosmicvllm.hardware._resolve_nvidia_smi", lambda: "test-smi" if out is not None else None)
    def run(argv, **kw):
        assert argv[:3] == ["test-smi", "-i", "1,0"]
        if out == "timeout":
            raise subprocess.TimeoutExpired("test-smi", 4)
        return SimpleNamespace(returncode=int(out == 1), stdout=str(out))
    monkeypatch.setattr(parallel.subprocess, "run", run)
    result = parallel.test_multi_gpu_configuration(HW, "1,0")
    assert result["ok"] is False and result["warnings"]
    assert "未通过" in result["summary"]
    assert any(not c["ok"] for c in result["checks"])


def test_known_cards_respond_out_of_order(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    monkeypatch.setattr("cosmicvllm.hardware._resolve_nvidia_smi", lambda: "test-smi")
    def run(argv, **kw):
        assert argv[:3] == ["test-smi", "-i", "1,0"]
        return SimpleNamespace(returncode=0, stdout="0, GPU-aaaa1234, 24000\n1, GPU-aaab1234, 9600\n")
    monkeypatch.setattr(parallel.subprocess, "run", run)
    result = parallel.test_multi_gpu_configuration(HW)
    assert result["ok"] and result["gpu_count"] == 2 and result["heterogeneous"]
    assert "硬件检查通过" in result["summary"]
    assert [g["index"] for g in result["selected_gpus"]] == [1, 0]
    assert result["cuda_visible_devices"] == "GPU-aaab1234,GPU-aaaa1234"


@pytest.mark.parametrize("before,new,budget", [
    (11000, 9600, 8832), (9000, 12000, 8232), (8000, 1024, 256),
    (11000, 11000, 10232), (0, 9600, 0), (11000, 768, 0), (11000, 0, 0),
])
def test_confirmed_memory_under_concurrent_load(monkeypatch, before, new, budget):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    monkeypatch.setattr("cosmicvllm.hardware._resolve_nvidia_smi", lambda: "test-smi")
    monkeypatch.setattr(parallel.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=f"0, GPU-aaaa1234, 24000\n1, GPU-aaab1234, {new}\n"))
    hw = deepcopy(HW)
    hw["gpus"][1]["vram_free_mib"] = before
    original = deepcopy(hw)
    r = parallel.test_multi_gpu_configuration(hw)
    assert hw == original
    assert r["ok"] == bool(budget)
    if not budget:
        assert r["max_memory"] == {} and r["tensor_split"] == "" and not r["tensor_split_ratios"]
        assert r["cuda_visible_devices"] == "" and not r["tensor_split_percent"]
        assert not any("--tensor-split" in c["detail"] for c in r["checks"])
        return
    assert [c["index"] for c in r["selected_gpus"]] == [1, 0]
    assert r["tensor_split"] == f"{budget},23232"
    assert r["max_memory"] == {"0": f"{budget}MiB", "1": "23232MiB"}
    assert r["free_vram_gib"] == round((min(before, new) + 24000) / 1024, 2)
    assert sum(r["tensor_split_percent"]) == 100
    expected = " : ".join(f"{pct}%" for pct in r["tensor_split_percent"])
    assert any(expected in c["detail"] for c in r["checks"])


@pytest.mark.parametrize("weights,percent", [
    ([31722,10937],[74,26]), ([1,1,1],[34,33,33]), ([1,2,3],[17,33,50]),
    ([0,0],[0,0]), ([0,90,10],[0,90,10]), ([24000],[100]), ([],[]),
])
def test_percent_conserves_capacity(weights, percent):
    assert parallel._split_percents(weights) == percent


def test_readback_rejects_duplicate_unknown_card(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("cosmicvllm.hardware._resolve_nvidia_smi", lambda: "test-smi")
    hw = deepcopy(HW)
    hw["gpus"][1]["gpu_uuid"] = None
    monkeypatch.setattr(parallel.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="0, GPU-aaaa1234, 24000\n1, GPU-aaaa1234, 11000\n"))
    result = parallel.test_multi_gpu_configuration(hw)
    assert not result["ok"] and result["max_memory"] == {} and result["tensor_split"] == ""

