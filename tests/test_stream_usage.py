import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from cosmicvllm.api import create_app
from cosmicvllm.stream_usage import CompletionStats


def chunk(**delta):
    return dict(choices=[dict(delta=delta, finish_reason=None)])


@pytest.mark.parametrize("events,total,speed", [
    ([chunk(content="内容")]*5, 0, 0),
    ([chunk(content="OK")]*12 + [dict(usage={"completion_tokens":1})], 1, 0),
    ([chunk(content="OK")]*5 + [dict(usage={"completion_tokens":0})], 0, 0),
    ([dict(**chunk(content="OK"), usage={"completion_tokens":1})], 1, 0),
    ([dict(**chunk(content="OK"), timings={"predicted_n":12,"predicted_per_second":45.5})], 12, 45.5),
    ([dict(timings={"predicted_n":3,"predicted_per_second":200.2})], 3, 0),
    ([dict(usage={"completion_tokens":7}),dict(timings={"predicted_n":9,"predicted_per_second":44})], 7, 44),
    ([dict(usage={"completion_tokens":-8, "prompt_tokens":-5})],0,0),
    ([dict(timings={"predicted_n":"oops", "predicted_per_second":"bad"})],0,0),
    ([dict(timings={"predicted_n":10, "predicted_per_second":float('nan')})],10,0),
    ([dict(timings={"predicted_n":13, "predicted_per_second":float('inf')})],13,0),
    ([dict(usage={"completion_tokens":True})],0,0),
    ([None, {}, [], dict(choices="test"),dict(choices=[{"delta":1}])],0,0),
])
def test_counts_only_engine_metrics(events,total,speed):
    stats=CompletionStats(42)
    for event in events:
        stats.observe(event)
    assert stats.tokens==total and stats.tps==speed
    assert stats.prompt_tokens==42


def test_reasoning_counts_for_ttft_but_not_visible_output():
    stats=CompletionStats(0)
    assert not stats.observe(chunk(role="assistant"))
    assert stats.observe(chunk(reasoning_content="思考"))
    assert not stats.output
    assert not stats.observe(chunk(content="回复"))
    assert stats.output
    assert not stats.observe(dict(usage={"completion_tokens":8, "prompt_tokens":11}))
    assert not stats.observe(dict(timings={"predicted_n":6,"prompt_n":9}))
    assert stats.tokens==8 and stats.prompt_tokens==11


@pytest.mark.parametrize("key", ["function_call", "tool_calls", "content", "audio"])
def test_output_kinds(key):
    stats=CompletionStats(0)
    assert stats.observe(chunk(**{key:"result"}))
    assert stats.output


@pytest.mark.parametrize("scenario", ["full","tiny","empty","error","tool","unmetered"])
def test_stream_is_passed_through_and_metered_once(tmp_path, scenario):
    (tmp_path/"config.json").write_text(json.dumps({
        "cosmic_account":{"logged_in":True,"account_id":"fixture","site":"global"}
    }))
    slot={"status":"ready","engine_id":"standard","backend_url":"http://127.0.0.1:11990","served_model_id":"fixture"}
    events=[chunk(role="assistant")]
    if scenario in {"tiny","full","unmetered"}:
        events.extend([chunk(content="x") for _ in range(12)])
    if scenario=="tool":
        events.append(chunk(tool_calls=[{"id":"a"}]))
    if scenario=="error":
        events.append({"error":{"message":"private backend detail"}})
    if scenario=="tiny":
        events.append({"usage":{"prompt_tokens":15,"completion_tokens":2}})
    if scenario=="full":
        events.append({"usage":{"prompt_tokens":17,"completion_tokens":5},
                       "timings":{"predicted_n":5,"predicted_per_second":54.65}})
    events.append({"choices":[{"delta":{},"finish_reason":"stop"}]})
    wire="".join(f"data: {json.dumps(e)}\n\n" for e in events)+"data: [DONE]\n\n"
    response=httpx.Response(200, content=wire.encode(), headers={"content-type":"text/event-stream"})
    with patch("cosmicvllm.api.get_hardware_snapshot", return_value={}), \
        patch("cosmicvllm.api.sync_local_vllm_usage_to_cloud", return_value=None), \
        TestClient(create_app(data_dir=tmp_path),client=("127.0.0.1",50000)) as client, \
        patch("cosmicvllm.api.RuntimeSupervisor.resolve_slot",return_value=slot), \
        patch.object(httpx.AsyncClient,"send",new=AsyncMock(return_value=response)):
        r=client.post("/v1/chat/completions",json={"model":"fixture","stream":True,
                    "messages":[{"role":"user","content":"hi"}]})
        assert r.status_code==200 and wire in r.text
        entry=client.get("/api/gateway/logs").json()["entries"][0]
        assert entry["status"]==(502 if scenario in ("empty","error") else 200)
        assert "private backend detail" not in entry["error"]
        assert entry["completion_tokens"]=={"tiny":2,"full":5}.get(scenario,0)
        if scenario=="full":
            assert 54.5<=entry["tps"]<=54.8 and entry["prompt_tokens"]==17
        else:
            assert entry["tps"]==0
