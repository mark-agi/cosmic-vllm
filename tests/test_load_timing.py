import io
import json
from unittest.mock import Mock
import pytest

from cosmicvllm import supervisor as sup
from cosmicvllm.engines.adapters import EngineLaunchSpec
from cosmicvllm.load_timing import LoadHistory, LoadTiming, empty_cuda_cache, timing_key


def test_strata_timer_is_not_percent_or_deadline():
    clock = LoadTiming("compress_core", 66423878624 / 2**30)
    initial = clock.fields(0)
    assert initial["load_eta_source"] == "cold" and 480 < initial["load_remaining_s"] < 510
    assert clock.fields(30)["load_remaining_s"] == initial["load_remaining_s"] - 30
    late = clock.fields(530)
    assert late["load_eta_source"] == "overdue" and late["load_remaining_s"] is None
    assert late["load_timeout_remaining_s"] == 190
    assert LoadTiming("compress_core", 250).fields(0)["load_eta_source"] == "beyond_timeout"
    assert LoadTiming("unknown", 0).fields(20)["load_eta_source"] == "unknown"


def test_no_progress_can_be_inferred_from_early_http_200(monkeypatch):
    response = io.BytesIO(b'{"status":"loading","phase":"other","progress":{"done_bytes":0,"total_bytes":0}}')
    response.status = 200
    monkeypatch.setattr(sup.urllib.request, "urlopen", lambda *a, **kw: response)
    details = {}
    assert sup._probe_http_health("http://127.0.0.1", details) == "loading"
    slot = sup.ModelSlot("a", EngineLaunchSpec("cosmic_turbo","turbo_core",[]), {"size_gib":20}, "max_speed")
    sup.update_loading_health(slot, details, 50)
    assert slot.load_progress_pct < 15 and slot.to_dict()["load_eta_source"] == "cold"
    slot.timing.stage(100, "expert banks: slow path (serial build)")
    assert slot.timing.fields(200)["load_eta_source"] == "experts"
    assert slot.timing.fields(200)["load_remaining_s"] == 115
    slot.timing.stage(310, "GGUF expert banks: 40 layers, 18.3 GiB in host RAM")
    assert slot.timing.fields(311)["load_remaining_s"] == 14
    sup.update_loading_health(slot, {"phase":"warmup"}, 312)
    assert slot.load_progress_pct == 90 and not slot.verified_ready


def test_trust_two_valid_samples_only():
    clock = LoadTiming("turbo_core", 20, 110)
    clock.observe(10, 10, 100)
    clock.observe(10.5, 19, 100)
    assert clock.fields(10)["load_eta_source"] == "history"
    clock.observe(14, 30, 100)
    assert clock.fields(14)["load_eta_source"] == "transfer"
    assert clock.fields(14)["load_remaining_s"] == 28
    assert clock.fields(36)["load_eta_source"] == "history"
    clock.observe(37, 0, 180)
    assert clock.live_total is None


def test_volta_cache_check_and_startup(tmp_path):
    cache = tmp_path / "compute"
    assert empty_cuda_cache({"CUDA_CACHE_PATH": str(cache)})
    cache.mkdir()
    assert empty_cuda_cache({"CUDA_CACHE_PATH": str(cache)})
    (cache / "compiled").touch()
    assert not empty_cuda_cache({"CUDA_CACHE_PATH": str(cache)})
    assert LoadTiming("native_cuda_core", 15.4, cold_volta=True).fields(0)["load_remaining_s"] == 256
    assert LoadTiming("native_cuda_core", 15.4, 8).fields(0)["load_remaining_s"] == 8


def test_load_history_separates_models_engines_and_cards(tmp_path):
    f = tmp_path / "history.json"
    f.write_text("{bad json")
    store = LoadHistory(f)
    def key(driver="turbo_core", gpus="0", ctx=4096):
        return timing_key({"name":"private","path":"/private/file"},driver,"a",gpus,{"context_length":ctx},())
    for t in (5, 4, 9, 3, 1000, -9):
        store.remember(key(), t)
    recovered = LoadHistory(f)
    assert recovered.lookup(key()) == 5
    assert all(recovered.lookup(k) is None for k in (key("compress_core"),key(gpus="1"),key(ctx=8192)))
    assert "private" not in f.read_text()
    assert len(json.loads(f.read_text())) == 1
    LoadHistory(tmp_path / "missing" / "data.json").remember(key(), 5)


def test_each_slot_owns_its_clock_and_conflicting_requests_do_not_reuse():
    supv = sup.RuntimeSupervisor(lambda: None)
    model = {"id":"a","size_gib":20}
    slot = sup.ModelSlot("a",EngineLaunchSpec("cosmic_turbo","turbo_core",[]),model,"max_speed")
    other = sup.ModelSlot("b",EngineLaunchSpec("cosmic_compress","compress_core",[]),model,"balanced")
    supv._slots = {"a":slot,"b":other}
    slot.request = ("max_speed", None, None, None, "{}", False)
    d = supv.status()
    assert d["load_remaining_s"] == d["slots"][0]["load_remaining_s"] != d["slots"][1]["load_remaining_s"]
    assert supv.load(model,mode="max_speed",keep_existing=True)["slot_id"] == "a"
    for kwargs in ({"mode":"balanced"}, {"mode":"max_speed","engine_override":"cosmic_compress"},
                   {"mode":"max_speed","context_length":8192}):
        with pytest.raises(ValueError,match="不同"):
            supv.load(model,keep_existing=True,**kwargs)
    for status in ("error","ready"):
        slot.status = status
        assert "load_remaining_s" not in slot.to_dict()


def test_record_only_after_actual_ready(tmp_path, monkeypatch):
    f = tmp_path / "history.json"
    mgr = sup.RuntimeSupervisor(lambda: None, timing_path=f)
    slot = sup.ModelSlot("a", EngineLaunchSpec("cosmic_turbo","turbo_core",[]), {"size_gib":20},"max_speed")
    slot.timing_key = "a"*64
    mgr._slots["a"] = slot
    slot.started_at -= 9
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(sup,"_sample_proc_vram_gib",lambda _: 0)
    monkeypatch.setattr(sup,"_sample_proc_rss_gib",lambda _: 0)
    monkeypatch.setattr(sup,"_probe_http_health",lambda *a:"ok")
    def models(*_,**kwargs):
        res=io.BytesIO(b'{"data":[{"id":"ready"}]}')
        res.status=200
        return res
    monkeypatch.setattr(sup.urllib.request,"urlopen",models)
    def tick(_):
        assert not f.exists() and slot.status == "loading"
        slot.raw_ready_seen = True
    monkeypatch.setattr(sup.time,"sleep",tick)
    mgr._wait_ready(slot,proc)
    assert slot.verified_ready and slot.status == "ready"
    assert LoadHistory(f).lookup(slot.timing_key) == pytest.approx(9,abs=.2)


def test_config_dump_and_early_http_do_not_jump_past_the_expert_stage():
    mgr = sup.RuntimeSupervisor(lambda: None)
    slot = sup.ModelSlot("a", EngineLaunchSpec("cosmic_turbo","turbo_core",[]), {"size_gib":21}, "max_speed")
    mgr._slots[slot.slot_id] = slot
    startup = [
        "ServerArgs(model_path='q.gguf', speculative_algorithm=None, radix=True)",
        "INFO: Application startup complete.",
        "INFO: Uvicorn running on http://127.0.0.1",
        "INFO Resolved config: moe_strategy='offload', speculative=False",
    ]
    def read_log(lines):
        pipe = io.StringIO("\n".join(lines))
        mgr._pump_logs(slot, Mock(stdout=pipe))
        assert pipe.closed

    read_log(startup)
    assert slot.load_progress_pct < 15 and not slot.raw_ready_seen
    read_log(["expert banks: slow path (serial build)"])
    assert slot.load_progress_pct == 35 and "专家缓存" in slot.load_stage
    assert slot.to_dict()["load_eta_source"] == "experts"
    read_log(["GGUF expert banks: 40 layers", "Start capturing CUDA graphs"])
    assert slot.load_progress_pct == 90 and not slot.raw_ready_seen
    assert slot.to_dict()["load_eta_source"] == "warmup"


def test_overrun_uses_displayed_deadline():
    timing = LoadTiming("native_cuda_core", 15.4, previous=7.11)
    assert timing.fields(0)["load_remaining_s"] == 8
    assert timing.fields(7.2)["load_remaining_s"] == 1
    assert timing.fields(8)["load_eta_source"] == "overdue"


def test_backend_name_uses_actual_apple_engine():
    slot = sup.ModelSlot("a", EngineLaunchSpec("vllm", "cosmic_apple_mlx", []), {}, "balanced")
    assert slot.to_dict()["engine_label"] == "Apple 目录推理 · MLX"
