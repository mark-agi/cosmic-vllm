"""Validate what the dashboard is allowed to schedule and how it labels a run."""
import json
from copy import deepcopy

from fastapi.testclient import TestClient
import httpx
import pytest

from cosmicvllm import api

CARDS = [
    dict(index=0, name="Tesla V100", gpu_uuid="GPU-a", vram_total_mib=32768, vram_free_mib=23000),
    dict(index=1, name="GeForce RTX 4070", gpu_uuid="GPU-b", vram_total_mib=12288, vram_free_mib=11500),
]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    hw = {"gpus": deepcopy(CARDS), "ram": {}, "total_vram_gib": 44.0}
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **kw: hw)
    monkeypatch.setattr(api, "scan_library", lambda *args: [])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    (tmp_path / "config.json").write_text(json.dumps({"tunnel_enabled": False, "auto_bind_cloud": False,
                                                       "cosmic_account": {"logged_in": True, "account_id": "fixture"}}))
    app = api.create_app(data_dir=tmp_path)
    yield app
    assert hw["gpus"] == CARDS


@pytest.mark.parametrize("mask,expected", [
    ("1", [1]), ("GPU-b", [1]), ("1,0", [1, 0]), ("GPU-a,GPU-b", [0, 1]),
    ("", []), ("-1", []), ("GPU-c", []), (None, None),
])
def test_inventory_respects_scope_and_order(lab, monkeypatch, mask, expected):
    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with TestClient(lab, client=("127.0.0.1", 41199)) as c:
        data = c.get("/api/hardware").json()
        assert data.get("launch_gpu_indices") == expected
        assert data["gpus"] == CARDS
        assert data["total_vram_gib"] == 44.0


def test_speed_matrix_uses_visible_card(lab):
    with TestClient(lab, client=("127.0.0.1", 41199)) as c:
        res = c.get("/api/hardware/speed-matrix")
        assert res.status_code == 200
        stats = res.json()
        assert stats["gpu_count"] == 1
        assert "4070" in stats["gpu_name"]
        assert stats["total_vram_gib"] == 12.0


@pytest.fixture
def runtime(monkeypatch):
    info = dict(status="ready", backend_url="http://127.0.0.1:18080", served_model_id="local",
                engine_id="standard", engine_label="test", model={}, gpu_ids="1")
    monkeypatch.setattr(api.RuntimeSupervisor, "status", lambda self: info)
    real = httpx.AsyncClient
    clients = []
    events = []

    def handle(request):
        assert str(request.url) == info["backend_url"] + "/v1/chat/completions"
        assert json.loads(request.content)["stream_options"]["include_usage"]
        rows = (e if isinstance(e, str) else json.dumps(e) for e in events)
        return httpx.Response(200, content="".join(f"data: {e}\r\n\r\n" for e in rows).encode())

    def factory(*args, **kw):
        assert not kw["trust_env"] and not kw["follow_redirects"]
        c = real(*args, transport=httpx.MockTransport(handle), **kw)
        clients.append(c)
        return c
    monkeypatch.setattr(httpx, "AsyncClient", factory)
    return info, clients, events


WORD = {"choices": [{"delta": {"content": "Several words in a single event."}}]}
USAGE = {"usage": {"completion_tokens": 17}}
TIMING = {"timings": {"predicted_n": 17, "predicted_per_second": 42.25}}
END = "[DONE]"
URL = "/api/runtime/benchmark"


def test_client_closes_and_speed_is_not_chunk_count(lab, runtime):
    info, clients, events = runtime
    events.extend([WORD] * 34 + [TIMING, USAGE, END])
    for n in (1, 2):
        with TestClient(lab, client=("127.0.0.1", 41199)) as c:
            for _ in range(2):
                res = c.post(URL)
                assert res.status_code == 200
                data = res.json()
                assert data["gpu_indices"] == [1] and "4070" in data["gpu_name"]
                assert data["tps_source"] == "engine" and data["tps"] == round(42.25, 1)
                assert data["completion_tokens"] == 17
            assert len(clients) == n and not clients[-1].is_closed
        assert clients[-1].is_closed


@pytest.mark.parametrize("model,ids,name", [
    ({"host_cards": [CARDS[1], CARDS[0]]}, [1, 0], "GeForce RTX 4070 + Tesla V100"),
    ({"host_cards": [], "is_apple_silicon": True, "host_gpu_name": "Apple M1"}, [], "Apple M1"),
    ({"host_cards": []}, [], "CPU"),
])
def test_real_usage_without_rate_and_slot_snapshot(lab, runtime, model, ids, name):
    info, _, events = runtime
    info["model"] = model
    events.extend([WORD, USAGE, END])
    with TestClient(lab, client=("127.0.0.1", 41199)) as c:
        data = c.post(URL).json()
        assert data["gpu_indices"] == ids and data["gpu_name"] == name
        assert data["completion_tokens"] == 17 and data["tps_source"] == "end_to_end"


@pytest.mark.parametrize("stream", [
    [WORD, TIMING], [WORD, END], [WORD, USAGE, {"error": "failure"}, END],
    [WORD, "invalid", USAGE, END], [USAGE, END], [{"choices": [{"delta": {"reasoning_content": "thinking"}}]}, USAGE, END],
    [WORD, {"usage": {"completion_tokens": 3}}, END],
])
def test_no_score_for_incomplete_unmetered_or_too_short(lab, runtime, stream):
    _, clients, events = runtime
    events.extend(stream)
    with TestClient(lab, client=("127.0.0.1", 41199)) as c:
        res = c.post(URL)
        assert res.status_code == 502 and "tps" not in res.json()
    assert clients[0].is_closed


def test_protected_before_signin(tmp_path):
    with TestClient(api.create_app(data_dir=tmp_path), client=("127.0.0.1", 41199)) as c:
        for method, path in [("GET", "/api/hardware"), ("GET", "/api/hardware/speed-matrix"), ("POST", URL)]:
            response = c.request(method, path)
            assert response.status_code == 401 and response.json()["detail"] == "COSMIC_AUTH_REQUIRED"


def test_library_and_market_do_not_count_hidden_capacity(monkeypatch):
    from cosmicvllm.hardware import evaluate_model_fit
    hw = {"gpus": CARDS, "ram": {"total_gib": 64}, "total_vram_gib": 44}
    for mask, expected in [("1", "hybrid_ok"), ("0", "full_vram"), ("", "hybrid_ok")]:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert evaluate_model_fit(20 * 1024**3, True, "example.gguf", hw)["fit"] == expected


@pytest.mark.parametrize("mask,mb,complete,target", [
    ("1", 32768, True, None), ("0", 16384, True, None), ("0", 32768, False, None),
    ("0", 32768, True, "v100"), ("", 32768, True, None), ("GPU-a", 32510, True, "v100"),
])
def test_binary_target_filter(monkeypatch, mask, mb, complete, target):
    from cosmicvllm.runtimes import _hyper_target_for_scope
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    hw = {"gpu_inventory_complete": complete, "hyper_core_target": "v100",
          "gpus": [dict(CARDS[0], vram_total_mib=mb), CARDS[1]]}
    assert _hyper_target_for_scope(hw) == target


@pytest.mark.parametrize("scope,rc,output,ok", [
    ("1", 0, "usage", False), ("0", 0, "", False), ("0", 1, "CUDA error", False),
    ("0", 0, "usage: server --help", True),
])
def test_probe_checks_scope_and_exit(monkeypatch, tmp_path, scope, rc, output, ok):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from cosmicvllm import runtimes as rt
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", scope)
    monkeypatch.setattr(rt.platform, "system", lambda: "Linux")
    exe = tmp_path / "tool"
    exe.touch()
    cfg = SimpleNamespace(resolved_binaries=lambda: {"cosmic_hyper":str(exe)})
    run = Mock(return_value=SimpleNamespace(returncode=rc, stdout=output, stderr=""))
    monkeypatch.setattr(rt.subprocess, "run", run)
    probe = rt.probe_cosmic_hyper_status(cfg, {"gpus": CARDS}, force=True)
    assert probe["verified"] == ok
    assert run.call_count == int(scope == "0")
    assert "已就绪" not in probe["message"]
