import json
from pathlib import Path
from unittest.mock import Mock
import pytest
from fastapi.testclient import TestClient
from cosmicvllm import api, quickstart as qs
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters as ad


def card(index, gib, name, load=0):
    return dict(index=index, name=name, gpu_uuid=f"GPU-{index}", utilization_pct=load,
                vram_free_mib=gib * 1024, vram_total_mib=gib * 1024,
                volta_revive_supported="V100" in name)


def machine(*gpus, ram=32, apple=False):
    return dict(gpus=list(gpus), ram=dict(total_gib=ram, available_gib=ram), is_apple_silicon=apple,
                total_vram_gib=sum(g["vram_total_mib"] for g in gpus)/1024)


def model(k, size, **other):
    return dict(id=k, name=k, path="/fixture/"+k+".gguf", params=k, size_gib=size,
                format="gguf", complete_shards=True, is_moe=False, **other)


SMALL = model("Qwen2.5-1.5B-Q4_K_M", 1.05)
MOE = {**model("Qwen3.6-35B-A3B-UD-Q4_K_XL", 20.82), "is_moe": True, "expert_count": 256}
LARGE = model("Example-70B", 41)
V = card(0, 32, "Tesla V100-PCIE-32GB")
ADA = card(1, 12, "NVIDIA GeForce RTX 4070")
TWO = machine(V, ADA)


@pytest.fixture()
def setup(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COSMICVLLM_EDITION", "linux")
    monkeypatch.setattr(ad, "get_install_states", lambda: {})
    monkeypatch.setattr(ad, "turbo_compiler_missing", lambda _: False)
    monkeypatch.setattr(ad, "supports_parallel_switch", lambda cmd, flag: flag == "--gpu")
    monkeypatch.setattr(CosmicConfig, "resolved_binaries", lambda _: {
        "llamacpp": "lc", "strata": "sc", "freetoken": "ft", "kt": None})
    engines = [dict(id=e, available=True, formats=["gguf"])
               for e in ("standard", "cosmic_turbo", "cosmic_compress", "cosmic_universe")]
    monkeypatch.setattr(ad, "detect_all_engines", lambda _: engines)
    return engines


def tiers(hw=TWO, items=(SMALL, MOE, LARGE), pinned=None):
    return {o.public["mode"]: o for o in qs.recommendations(list(items), hw, CosmicConfig(), pinned)
            if not o.public.get("compatibility")}


def test_profile_order_and_defaults(setup):
    opts = tiers()
    assert [o.public["label"] for o in opts.values()] == ["速度模式", "适中模式", "压缩模式"]
    fast, medium, maxq = opts.values()
    assert fast.options["model_id"] == SMALL["id"] and fast.options["gpu_ids"] == "1"
    assert fast.options["engine"] == "cosmic_turbo" and fast.options["engine_config"] == {"single_user": True}
    assert fast.options["context_length"] == 4096
    assert medium.options["model_id"] == MOE["id"] and medium.options["gpu_ids"] == "0"
    assert medium.options["engine"] == "cosmic_compress"
    assert maxq.options["model_id"] == LARGE["id"]
    assert maxq.options["context_length"] == 16384
    assert all(o.options["keep_existing"] and not o.options["speculative"] for o in opts.values())
    assert all(not set(o.public) & {"path", "engine", "gpu_uuid", "engine_config"} for o in opts.values())


@pytest.mark.parametrize("model_name", ["mmproj-F16", "text-embedding-v3", "Reranker-7B", "BGE-reranker-v2", "whisper-tiny", "my-lora-7B"])
def test_filter_non_chat(setup, model_name):
    assert not tiers(items=[model(model_name, 1)])


@pytest.mark.parametrize("change", [{"complete_shards": False}, {"size_gib": 0}, {"size_gib": -1},
                                    {"size_gib": float("nan")}, {"max_context": 128}, {"format": "safetensors"},
                                    {"is_downloading": True}, {"capability": "audio"}])
def test_ignore_invalid_unavailable_or_incomplete(setup, change):
    assert not tiers(items=[{**SMALL, **change}])


def test_selected_and_no_implicit_upgrade(setup):
    opts = qs.recommendations([SMALL, MOE, LARGE], TWO, CosmicConfig(), SMALL["id"])
    assert len(opts) >= 4 and all(o.options["model_id"] == SMALL["id"] for o in opts)
    assert not tiers(pinned="Qwen")
    setup[1]["available"] = False
    assert tiers()["max_speed"].options["engine"] == "standard"
    for eng in setup:
        eng["available"] = False
    assert not tiers()


def test_context_limit_and_cpu_are_visible(setup):
    for pair in tiers(machine(), [{**SMALL, "max_context": 3000}]).values():
        assert pair.public["cpu"] and pair.public["placement"] == "仅 CPU"
        assert pair.options["allow_cpu_fallback"] and pair.options["context_length"] <= 3000
        assert pair.options["gpu_ids"] is None and pair.options["engine"] == "standard"
    assert not tiers(machine(ram=2))
    assert not tiers(machine(card(3, .01, "busy")))
    assert not tiers(machine(card(0, 32, "Apple M4"), ram=24, apple=True), [LARGE])


def test_physical_binding_changes_and_user_mask(setup, monkeypatch):
    old = tiers()["max_speed"]
    new = tiers(machine(V, {**ADA, "gpu_uuid": "GPU-NEW"}))["max_speed"]
    assert old.public["choice_id"] != new.public["choice_id"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-0")
    only = tiers()["max_speed"]
    assert only.public["gpu_ids"] == "0" and only.options["engine"] == "standard"


def test_no_volta_substitution_or_unneeded_parallel(setup):
    for t in tiers(machine(V), [SMALL]).values():
        assert t.options["engine"] == "standard" and t.options["gpu_ids"] == "0"
    big = model("Test-50B", 30)
    joined = machine(card(4, 21, "3080"), card(1, 21, "RTX 4090"), ram=4)
    assert tiers(joined, [big])["balanced"].public["gpu_ids"] == "4,1"
    assert tiers(joined, [SMALL])["balanced"].public["placement"] == "单卡显存"
    assert not tiers(machine(V, ram=5), [LARGE])


def test_preview_and_start_with_fresh_resources(setup, tmp_path, monkeypatch):
    (tmp_path/"config.json").write_text(json.dumps({"cosmic_account": {"logged_in": True}}))
    hw = machine()
    monkeypatch.setattr(api, "scan_library", lambda *_: [SMALL])
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **_: hw)
    load = Mock(return_value={"status": "loading"})
    monkeypatch.setattr(api.RuntimeSupervisor, "load", load)
    app = api.create_app(data_dir=tmp_path)
    cl = TestClient(app, client=("127.0.0.1", 50002))
    url = "/api/runtime/start"
    choice = cl.get("/api/runtime/presets").json()["choices"][0]
    assert cl.post(url, json=choice).status_code == 409
    assert cl.post(url, json={"choice_id": "wrong", "confirm_cpu": True}).status_code == 409
    assert not load.called
    payload = {**choice, "confirm_cpu": True, "engine_config": {"extra_args": "unsafe"}}
    assert cl.post(url, json=payload).status_code == 200
    assert load.call_args.kwargs["keep_existing"] and load.call_args.kwargs["allow_cpu_fallback"]
    assert "extra_args" not in load.call_args.kwargs["engine_config"]
    hw.update(TWO)
    assert cl.post(url, json=payload).status_code == 409 and load.call_count == 1
    monkeypatch.setattr(api.RuntimeSupervisor, "status", lambda _: {"active_count": 1})
    assert cl.post(url, json=payload).status_code == 409 and load.call_count == 1
    outside = TestClient(app, client=("192.0.2.11", 51333))
    assert outside.get("/api/runtime/presets").status_code == 401
    assert outside.post(url, json=payload).status_code == 401


@pytest.mark.parametrize("change", ["uuid", "path", "memory", "none"])
def test_launch_uses_one_verified_inventory_and_one_model_scan(setup, tmp_path, monkeypatch, change):
    (tmp_path / "config.json").write_text(json.dumps({"cosmic_account": {"logged_in": True}}))
    model_row = dict(SMALL)
    device = dict(V)
    inv = Mock(side_effect=lambda **_: machine(device, ram=6))
    scan = Mock(side_effect=lambda *_: [model_row])
    monkeypatch.setattr(api, "scan_library", scan)
    monkeypatch.setattr(api, "get_hardware_snapshot", inv)
    load = Mock(return_value={"status": "loading"})
    monkeypatch.setattr(api.RuntimeSupervisor, "load", load)
    app = api.create_app(data_dir=tmp_path)
    client = TestClient(app, client=("127.0.0.1", 50002))
    choice = client.get("/api/runtime/presets").json()["choices"][0]
    inv.reset_mock()
    scan.reset_mock()
    if change == "uuid":
        device["gpu_uuid"] = "GPU-replacement"
    elif change == "path":
        model_row["path"] = "/other/model.gguf"
    elif change == "memory":
        device["vram_free_mib"] = 200
    response = client.post("/api/runtime/start", json=choice)
    if change == "none":
        assert response.status_code == 200, response.text
        assert load.call_count == 1
        assert load.call_args.kwargs["model"]["host_cards"][0]["gpu_uuid"] == "GPU-0"
    else:
        assert response.status_code == 409, response.text
        assert not load.called
    assert sum(bool(c.kwargs.get("force")) for c in inv.call_args_list) == 1
    assert scan.call_count == 1


def test_small_mac_compact_only_for_gguf_when_short_context_fits(setup, monkeypatch):
    monkeypatch.setenv("COSMICVLLM_EDITION", "macos")
    hw = machine(card(0, 6, "Apple M1"), ram=8, apple=True)
    hw["ram"]["available_gib"] = 2.36
    small = dict(SMALL, block_count=28, kv_heads=2)
    assert not tiers(hw, [SMALL])  # unknown metadata needs a larger conservative KV estimate
    choices = tiers(hw, [small])
    assert set(choices) == {"max_speed", "balanced", "memory_tier"}
    for plan in choices.values():
        assert not plan.options["allow_cpu_fallback"]
        assert plan.options["context_length"] == 2048
        assert plan.options["engine"] == "standard"
        assert "2K" in plan.public["note"]
    assert not tiers(hw, [dict(small, format="mlx")])
    assert not tiers(hw, [dict(small, size_gib=1.3)])
    hw["ram"]["available_gib"] = 1.6
    assert not tiers(hw, [small])
    hw["ram"]["available_gib"] = 6.8
    assert tiers(hw, [SMALL])["balanced"].options["context_length"] == 8192
    assert not tiers(hw, [dict(SMALL, size_gib=6.1)])


@pytest.mark.parametrize("profile,memory", [
    ("apple_m1_8g",8), ("apple_m2_8g",8), ("apple_m2_16g",16), ("apple_m3_8g",8),
    ("apple_m3_16g",16), ("apple_m4_32g",32),
])
def test_calculator_unified_memory_not_counted_twice(profile, memory):
    from cosmicvllm.calculator import estimate_hardware_performance
    row = estimate_hardware_performance(gpu_model=profile, gpu_count=2, ram_gb=128, edition="macos")
    assert row["inputs"]["gpu_count"] == 1
    assert row["inputs"]["ram_gb"] == row["inputs"]["total_vram_gib"] == memory
    assert row["summary"]["unified_pool_gib"] == memory * .75


def test_revalidate_compact_choice_when_available_memory_increases(setup, monkeypatch):
    monkeypatch.setenv("COSMICVLLM_EDITION", "macos")
    hw = machine(card(0, 6, "Apple M1"), ram=8, apple=True)
    hw["ram"]["available_gib"] = 2.36
    m = dict(SMALL, block_count=28, kv_heads=2)
    choice = tiers(hw,[m])["balanced"].public["choice_id"]
    hw["ram"]["available_gib"] = 5.5
    normal = qs.recommendations([m], hw, CosmicConfig())
    assert choice not in {s.public["choice_id"] for s in normal}
    kept = qs.recommendations([m], hw, CosmicConfig(), revalidate=choice)
    assert len(kept)==1 and kept[0].options["context_length"]==2048
    assert not qs.recommendations([dict(m,path="/replaced.gguf")],hw,CosmicConfig(),revalidate=choice)
    hw["ram"]["available_gib"] = 1.6
    assert not qs.recommendations([m],hw,CosmicConfig(),revalidate=choice)


def test_apple_gap_is_only_advice_and_recovers_on_fresh_inventory(setup, monkeypatch, tmp_path):
    monkeypatch.setenv("COSMICVLLM_EDITION", "macos")
    (tmp_path / "config.json").write_text(json.dumps({"cosmic_account": {"logged_in": True}}))
    hw = machine(card(0, 6, "Apple M1"), ram=8, apple=True)
    hw["ram"]["available_gib"] = 1.7
    small = dict(SMALL, block_count=28, kv_heads=2)
    monkeypatch.setattr(api, "scan_library", lambda *_: [LARGE, small])
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **_: hw)
    load = Mock(return_value={"status": "loading"})
    monkeypatch.setattr(api.RuntimeSupervisor, "load", load)
    client = TestClient(api.create_app(data_dir=tmp_path), client=("127.0.0.1", 50102))
    url = "/api/runtime/presets"
    low = client.get(url).json()
    assert low["choices"] == [] and low["retry_memory"]
    assert low["memory"] == {"available_gib": 1.7, "target_gib": 2.3, "shortfall_gib": .6}
    assert "2.3 GiB" in low["hint"] and "0.6 GiB" in low["hint"]
    assert hw["ram"]["available_gib"] == 1.7
    assert not client.get(url, params={"model_id": LARGE["id"]}).json().get("retry_memory")
    assert not client.get(url, params={"model_id": "not-installed"}).json().get("memory")
    hw["ram"]["available_gib"] = low["memory"]["target_gib"]
    ok = client.get(url).json()
    assert not ok.get("retry_memory") and "memory" not in ok
    assert {choice["mode"] for choice in ok["choices"]} == set(qs.MODES)
    assert all(choice["context_length"] == 2048 for choice in ok["choices"])
    assert not load.called
    hw["ram"]["available_gib"] = 1.7
    assert client.post("/api/runtime/start", json=ok["choices"][0]).status_code == 409
    assert not load.called


@pytest.mark.parametrize("cause", ["missing-engine", "ram-unknown", "total-unknown", "too-large",
                                   "device-ceiling", "incomplete", "too-short", "unsupported"])
def test_apple_shortage_requires_a_compatible_2k_plan(setup, monkeypatch, cause):
    monkeypatch.setenv("COSMICVLLM_EDITION", "macos")
    hw = machine(card(0, 6, "Apple M1"), ram=8, apple=True)
    hw["ram"]["available_gib"] = 1.5
    model_ = dict(SMALL)
    if cause == "missing-engine":
        monkeypatch.setattr(ad, "detect_all_engines", lambda _: [])
    elif cause == "ram-unknown":
        hw["ram"]["available_gib"] = None
    elif cause == "total-unknown":
        hw["ram"]["total_gib"] = 0
    elif cause == "too-large":
        model_ = LARGE
    elif cause == "device-ceiling":
        hw["total_vram_gib"] = 1.0
    elif cause == "incomplete":
        model_["complete_shards"] = False
    elif cause == "too-short":
        model_["max_context"] = 1024
    elif cause == "unsupported":
        model_["format"] = "ninfer"
    targets = {}
    assert not qs.recommendations([model_], hw, CosmicConfig(), memory_targets=targets)
    assert not targets


@pytest.mark.parametrize("size, ram", [(0.49, 8), (1.24, 8), (1.26, 8), (4.82, 16), (13.3, 32)])
def test_unified_target_fits_without_double_counting(setup, monkeypatch, size, ram):
    monkeypatch.setenv("COSMICVLLM_EDITION", "macos")
    hw = machine(card(0, ram * .75, "Apple M1"), ram=ram, apple=True)
    hw["ram"]["available_gib"] = 1.2
    m = dict(SMALL, size_gib=size)
    targets = {}
    assert not qs.recommendations([m], hw, CosmicConfig(), memory_targets=targets)
    target = targets[m["id"]]
    hw["ram"]["available_gib"] = target - .11
    assert not tiers(hw, [m])
    hw["ram"]["available_gib"] = target
    assert set(tiers(hw, [m])) == set(qs.MODES)



@pytest.mark.parametrize("mode", ["balanced", "memory_tier"])
def test_small_resident_gguf_on_mixed_generation(setup, mode):
    old = tiers(machine(V), [SMALL])[mode].public
    for hw in (TWO, machine(ADA, V)):
        current = tiers(hw, [SMALL])[mode]
        assert current.options["gpu_ids"] == "1"
        assert current.options["engine"] == "cosmic_turbo"
        assert current.public["runtime_label"] == "Cosmic 极速引擎"
        assert current.public["context_length"] == old["context_length"]
        assert current.public["model_id"] == old["model_id"]
    # Old choices still revalidate against the exact device, including a user's manual choice.
    previous = qs.recommendations([SMALL], TWO, CosmicConfig(), revalidate=old["choice_id"])
    assert len(previous) == 1 and previous[0].options["gpu_ids"] == "0"


@pytest.mark.parametrize("mode", ["balanced", "memory_tier"])
def test_do_not_prefer_ada_without_close_match(setup, mode):
    for other in ({**ADA, "utilization_pct": 13}, {**ADA, "vram_free_mib": 2800},
                  {**ADA, "name": "RTX 4070 Laptop GPU"}, {**ADA, "name": "RTX 4050"}):
        assert tiers(machine(V, other), [SMALL])[mode].options["gpu_ids"] == "0"
    for m in (model("Example-7B", 4.5), {**SMALL, "is_moe": True}):
        assert tiers(TWO, [m])[mode].options["gpu_ids"] == "0"
    ampere = card(0, 40, "A100")
    assert tiers(machine(ampere, ADA), [SMALL])[mode].options["gpu_ids"] == "0"


@pytest.mark.parametrize("pin_supported", [False, True])
def test_q36_direct_api_preview_and_selected_card(setup, tmp_path, monkeypatch, pin_supported):
    (tmp_path / "config.json").write_text(json.dumps({"cosmic_account": {"logged_in": True}, "auto_bind_cloud": False}))
    monkeypatch.setattr(api, "scan_library", lambda *_: [MOE])
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **_: TWO)
    monkeypatch.setattr(ad, "supports_parallel_switch", lambda cmd, flag: pin_supported and flag == "--gpu")
    # Stop at the subprocess boundary. Use the actual hardware filter, engine
    # validation, context resolution and command builder on the load request.
    captured = []

    def capture(self, model, mode, engine_override, context_length, **kwargs):
        assert model["explicit_gpu_ids"] and [c["index"] for c in model["host_cards"]] == [1]
        spec = ad.resolve_launch_spec(model, CosmicConfig(), 18088, mode=mode,
                                      context_length=context_length, engine_override=engine_override)
        captured.append(spec)
        return {"status": "loading"}

    monkeypatch.setattr(api.RuntimeSupervisor, "load", capture)
    client = TestClient(api.create_app(tmp_path), client=("127.0.0.1", 50002))
    req = dict(model_id=MOE["id"], gpu_ids="1", mode="max_speed", engine="auto", context_length=4096)
    plan = client.post("/api/runtime/plan", json=req)
    assert plan.status_code == 200
    expected = "cosmic_compress" if pin_supported else "cosmic_turbo"
    assert plan.json()["recommended_engine"] == expected
    assert plan.json()["available"] is True
    manual = client.post("/api/runtime/plan", json={**req, "engine": "cosmic_compress"})
    assert manual.json()["available"] is pin_supported
    res = client.post("/api/runtime/load", json=req)
    assert res.status_code == 200, res.text
    assert len(captured) == 1 and captured[0].engine_id == expected
    assert captured[0].internal_driver == plan.json()["backend_driver"]
    if pin_supported:
        argv = captured[0].command
        assert argv[argv.index("--gpu") + 1] == "1"


def test_no_preset_with_unsupported_device_pin(setup, monkeypatch):
    before = tiers(machine(ADA), [MOE])["max_speed"]
    assert before.options["engine"] == "cosmic_compress"
    monkeypatch.setattr(ad, "supports_parallel_switch", lambda *_: False)
    assert not qs.recommendations([MOE], machine(ADA), CosmicConfig(), revalidate=before.public["choice_id"])
    assert tiers(machine(ADA), [MOE])["max_speed"].options["engine"] == "standard"

def test_volta_qwen4_gguf_missing_or_complete_and_tp_probe(setup,monkeypatch,tmp_path):
    vf=tmp_path/"vf"
    vf.touch()
    monkeypatch.setattr(CosmicConfig, "resolved_binaries",lambda _:dict(freetoken="ft",strata="st",kt=None,volta_vf=str(vf)))
    for row in setup:
        if row["id"]=="standard": row["available"]=False
    machine_v=machine(card(0,16,"Tesla V100-SXM2-16GB"),card(1,16,"Tesla V100-SXM2-16GB"),ram=63)
    item={**model("Qwen4-35B-A3B-GSQ-RCO-Q4_K_S",39.75),"shards":2,"architecture":"qwen4exp","is_moe":True}
    assert not tiers(machine_v,[dict(item,complete_shards=False)])
    single=tiers(machine_v,[item])["max_speed"]
    assert single.options["gpu_ids"] in ("0","1")
    monkeypatch.setattr(ad,"supports_parallel_switch",lambda args,flag:flag=="--tensor-parallel-size")
    options=tiers(machine_v,[item])
    assert all(s.options["engine"]=="cosmic_turbo" for s in options.values())
    # qwen4exp GGUF embeddings are non-shardable across TP>1, so single-card Volta is preserved
    assert options["max_speed"].options["gpu_ids"] in ("0", "1")
    shardable = {**model("Qwen3-30B-A3B-Q4_K_M", 22.0), "architecture": "qwen3moe", "is_moe": True}
    shardable_opts = tiers(machine_v, [shardable])
    assert shardable_opts["max_speed"].options["gpu_ids"] == "0,1"
    monkeypatch.setattr(ad,"supports_parallel_switch",lambda *_:False)
    assert not qs.recommendations([shardable],machine_v,CosmicConfig(),revalidate=shardable_opts["max_speed"].public["choice_id"])
