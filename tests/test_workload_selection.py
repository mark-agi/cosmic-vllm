import json
from unittest.mock import patch, AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from cosmicvllm.api import create_app
from cosmicvllm.supervisor import RuntimeSupervisor


def resident(slot, backend, name="one", ctx=8192):
    return dict(model={"id": name, "name": "Qwen"}, status="ready", verified_ready=True,
                is_primary=slot == "a", slot_id=slot, served_model_id="q", context_length=ctx,
                engine_id="cosmic_turbo" if backend == "FreeToken" else "cosmic_compress",
                backend_url="http://127.0.0.1:" + ("11991" if slot == "a" else "11992"),
                backend_name=backend, supports_anthropic_native=True)


def test_same_weights_only_no_unload_or_wrong_primary(monkeypatch):
    pool = RuntimeSupervisor(lambda: None)
    free, strata = resident("a", "FreeToken"), resident("b", "Strata")
    monkeypatch.setattr(pool, "ready_slots", lambda: [free, strata])
    assert pool.select_ready_slot("one", workload="short") == strata
    assert pool.select_ready_slot("q", workload="long") == free
    assert pool.select_ready_slot("q", slot_id="b") == strata
    assert pool.select_ready_slot("q", slot_id="gone") is None
    assert pool.select_ready_slot("other", workload="short") is None
    assert pool.select_ready_slot("other", slot_id="a") is None
    assert pool.select_ready_slot("other") == free  # legacy default
    strata["context_length"] = 4096
    assert pool.select_ready_slot("one", workload="short") == free
    strata["model"]["id"] = "two"
    with pytest.raises(ValueError):
        pool.select_ready_slot("q", workload="short")
    assert pool.select_ready_slot("one", workload="short") == free
    strata["verified_ready"] = False
    assert pool.select_ready_slot("q", slot_id="b") is None


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_protocol_routes_and_rejects_stale_selection(tmp_path, path):
    (tmp_path / "config.json").write_text(json.dumps({
        "cosmic_account": {"logged_in": True, "site": "cn", "account_id": "fixture"}}))
    app = create_app(data_dir=tmp_path)
    answer = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
              "content": [{"type": "text", "text": "ok"}]}
    both = [resident("a", "FreeToken"), resident("b", "Strata")]
    with TestClient(app, client=("127.0.0.1", 50000)) as client, \
            patch.object(RuntimeSupervisor, "ready_slots", return_value=both), \
            patch.object(httpx.AsyncClient, "post", new=AsyncMock(return_value=httpx.Response(200, json=answer))) as send:
        body = {"model": "one", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
        for headers, port in [({"x-cosmic-workload": "short"}, "11992"),
                              ({"x-cosmic-workload": "long"}, "11991"),
                              ({"x-cosmic-slot": "b"}, "11992")]:
            assert client.post(path, headers=headers, json=body).status_code == 200
            assert send.await_args.args[0] == "http://127.0.0.1:" + port + path
            assert send.await_args.kwargs["json"]["model"] == "q"
        for headers, code in [({"x-cosmic-slot": "gone"}, 503),
                              ({"x-cosmic-workload": "other"}, 400),
                              ({"x-cosmic-slot": "a", "x-cosmic-workload": "short"}, 400)]:
            assert client.post(path, headers=headers, json=body).status_code == code
        assert send.await_count == 3
