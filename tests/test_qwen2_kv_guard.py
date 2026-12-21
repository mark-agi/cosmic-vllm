from pathlib import Path

import pytest

from cosmicvllm.engines import adapters as ad

MODEL = dict(name="qwen2.5-1.5b-instruct-q4_k_m", format="gguf", block_count=28, kv_heads=2,
             path="/test/qa-model.gguf", size_gib=1.04, max_context=65536)
CAPS = {"-ctk", "-ctv", "-fa", "--k-cache-hadamard", "-np"}


def plan(kv, *, m=None, apple=False, options=None):
    return ad.plan_auto_offload(dict(MODEL if m is None else m), "standard", 32768, kv_request=kv,
                                total_vram_gib=8, free_vram_gib=3.0, is_apple_silicon=apple,
                                engine_config=options)


@pytest.mark.parametrize("kv", ["auto", "q4", "q4_0", "iso3", "turboquant_iso3", "turbo2"])
@pytest.mark.parametrize("apple", [True, False])
def test_qwen2_kv_estimate_follows_safe_cache(kv, apple):
    p = plan(kv, apple=apple)
    ref = plan("q8_0", apple=apple)
    assert p["kv_type"] == "q8_0" and "Q8_0" in p["summary"]
    assert p["vram_est_gib"] == ref["vram_est_gib"]
    assert p["ram_est_gib"] == ref["ram_est_gib"]
    if kv != "auto":
        assert "Qwen2" in p["warning"]


@pytest.mark.parametrize("arch,name,expected", [
    ("qwen2", "renamed", "q8_0"), (" QWEN2 ", "renamed", "q8_0"),
    ("qwen35", MODEL["name"], "q4_0"), ("qwen2moe", "qwen2", "q4_0"),
    ("", "Qwen2-7B", "q8_0"), ("", "org/Qwen2.5-Coder-7B", "q8_0"),
    ("", "Qwen3.6-35B-A3B", "q4_0"), ("", "Qwen20B", "q4_0"),
    ("", "notqwen2-7b", "q4_0"), ("", "gemma-q4_0", "q4_0"),
])
def test_architecture_over_filename(arch, name, expected):
    p = plan("q4_0", m=dict(MODEL, architecture=arch, name=name))
    assert p["kv_type"] == expected


@pytest.mark.parametrize("raw,expected", [("q4_0","q8_0"), ("q4_1","q8_0"), ("q8_0","q8_0"), ("f16","f16")])
def test_native_argv_uses_planned_cache(raw, expected):
    cmd, _, opts = ad._build_native_llama_cmd("llama-server", dict(MODEL), "standard", 12345,
        2048, "auto", CAPS, 8, 3, engine_config={"kv_cache_type": raw, "extra_args":"--seed 42"})
    assert cmd[cmd.index("-ctk")+1] == cmd[cmd.index("-ctv")+1] == opts["kv_cache"] == expected
    assert "--k-cache-hadamard" not in cmd
    assert cmd[-2:] == ["--seed", "42"]


@pytest.mark.parametrize("extra", ["-ctk q4_0", "--cache-type-k q4_0", "--cache-type-k=q4_0", "-ctk 'q4_0'"])
def test_reject_conflicting_cache_overrides(extra):
    with pytest.raises(ValueError, match="Qwen2"):
        ad._build_native_llama_cmd("llama-server", dict(MODEL), "standard", 12345,
            2048, "q8_0", CAPS, 8, 3, engine_config={"extra_args":extra})


def test_read_file_metadata_even_if_renamed(tmp_path: Path, monkeypatch):
    f = tmp_path / "qa.gguf"
    f.touch()
    monkeypatch.setattr(ad, "read_gguf_metadata", lambda _: {"architecture":"qwen2"})
    assert plan("q4_0", m=dict(MODEL, path=str(f), name="qa"))["kv_type"] == "q8_0"
