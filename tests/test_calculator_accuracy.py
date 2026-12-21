import pytest
from cosmicvllm.calculator import estimate_hardware_performance as estimate


def row(result, name="m-125b-moe"):
    return next(m for m in result["models"] if m["id"] == name)


def test_exact_variant_requires_capacity_and_single_volume():
    result = estimate(quant_level="q2", ram_gb=32, ssd_gb=40, hdd_gb=42)
    large = row(result)
    assert large["weight_source"] == "file"
    assert large["size_gib"] == 61.86
    assert large["status"] == "insufficient"
    assert not large["fits_storage"]
    assert not large["fits_concurrency"]
    assert large["decode_tps"] == 0
    assert row(estimate(quant_level="q2", ssd_gb=65, hdd_gb=0))["fits_storage"]


def test_manual_weight_does_not_reuse_a_different_models_variant():
    args = dict(quant_level="q2", custom_params_b=125, custom_is_moe=True)
    assert estimate(**args)["custom_model"]["weight_source"] == "estimate"
    assert estimate(**args)["custom_model"]["size_gib"] == 42.5
    custom = estimate(**args, custom_weight_gib=65.5)["custom_model"]
    assert custom["weight_source"] == "manual"
    assert custom["size_gib"] == 65.5
    dense = lambda size: estimate(custom_params_b=7, custom_weight_gib=size)["custom_model"]
    assert dense(4)["decode_tps"] > dense(8)["decode_tps"]


@pytest.mark.parametrize("weight", [0, -2, float("nan"), float("inf")])
def test_invalid_file_size_is_rejected(weight):
    with pytest.raises(ValueError):
        estimate(custom_params_b=7, custom_weight_gib=weight)


def test_mixed_dense_auto_and_35b_reference():
    args = dict(gpu_model="v100_32g", extra_gpus=[{"gpu_model":"rtx_4070_12g"}], edition="linux")
    result = estimate(**args)
    assert result["inputs"]["total_vram_gib"] == 44
    assert row(result, "m-35b-moe")["size_gib"] == round(22360456160 / 2**30, 2)
    assert row(result, "m-27b")["mode_label"].startswith("llama.cpp")
    assert row(result, "m-27b")["decode_tps"] == row(estimate(**args, inference_mode="standard"), "m-27b")["decode_tps"]
