"""Real loopback SSE transport with a disposable model and gateway."""
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import pytest
from fastapi.testclient import TestClient

from cosmicvllm import api


def event(data):
    return b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n"


def choice(content=None, finish=None, **delta):
    if content is not None:
        delta["content"] = content
    return event({"choices": [{"delta": delta, "finish_reason": finish}]})


WORD = choice("你好🌱")
ROLE = choice(role="assistant")
END = b"data: [DONE]\n\n"
STOP = choice(finish="stop")
USAGE = event({"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 11}})
TOOL = choice(tool_calls=[{"index": 0, "function": {"name": "time"}}])


@pytest.fixture
def chat(tmp_path, monkeypatch):
    chunks = []
    recorded = []

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                if isinstance(chunk, Event):
                    chunk.wait(2)
                    continue
                self.wfile.write(chunk)
                self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    monkeypatch.setattr(api.RuntimeSupervisor, "select_ready_slot", lambda *a, **kw: {
        "backend_url": f"http://127.0.0.1:{server.server_port}",
        "status": "ready", "served_model_id": "fixture", "engine_id": "standard",
    })
    monkeypatch.setattr(api.UsageLedger, "record_inference", lambda _, **kw: recorded.append(kw))
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **kw: {})
    monkeypatch.setattr(api, "sync_local_vllm_usage_to_cloud", lambda *a, **kw: None)
    (tmp_path / "config.json").write_text(json.dumps({
        "cosmic_account": {"logged_in": True, "account_id": "fixture", "site": "global"},
        "tunnel_enabled": False, "auto_bind_cloud": False,
    }))
    try:
        with TestClient(api.create_app(data_dir=tmp_path), client=("127.0.0.1", 50000)) as client:
            requests = 0

            def post(*pieces):
                nonlocal requests
                requests += 1
                chunks[:] = pieces
                result = client.post("/v1/chat/completions", json={
                    "model": "fixture", "stream": True, "messages": [{"role": "user", "content": "hi"}],
                })
                assert result.status_code == 200  # Headers were already sent.
                entries = client.get("/api/gateway/logs").json()["entries"]
                assert len(entries) == requests
                assert not client.get("/api/gateway/live").json()["active_tasks"]
                return result.content, entries[0], list(recorded)

            yield post
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


@pytest.mark.parametrize("wire", [
    b"", ROLE, b": keepalive\n\n", WORD, WORD + USAGE,
    choice(reasoning_content="thinking"), ROLE + END, choice(reasoning_content="thinking") + END,
    WORD + b'data: {"choices":', WORD + b'data: invalid\n\n' + END,
    WORD + b'data: {"bad":"\xff"}\n\n' + END,
    WORD.rstrip(), WORD + choice(finish={1: True}),
], ids=["empty", "role", "comment", "partial", "partial_usage", "reasoning",
        "role_done", "reasoning_done", "cut_json", "invalid_json", "invalid_utf8", "cut_no_lf", "bad_reason"])
def test_incomplete_stream_is_not_a_success(chat, wire):
    result, log, recorded = chat(wire)
    assert log["status"] == 502 and log["error"]
    assert log["tps"] == 0 and not recorded
    payloads = [line[5:].strip() for line in result.splitlines() if line.startswith(b"data:")]
    assert payloads[-1] == b"[DONE]" and payloads.count(b"[DONE]") == 1
    events = [json.loads(item.decode()) for item in payloads[:-1]]
    assert events[-1]["error"]["type"] == "stream_error"
    if wire.startswith(WORD):
        assert WORD in result


@pytest.mark.parametrize("wire,tokens", [
    (WORD + STOP, 0), (WORD + END, 0), (WORD + STOP + USAGE, 11),
    (WORD + USAGE + END, 11), (WORD + STOP + USAGE + END, 11),
    (TOOL + choice(finish="tool_calls") + USAGE + END, 11),
    (WORD + choice(finish="length") + USAGE + END, 11),
    (WORD + STOP.rstrip(), 0), (WORD + END.rstrip(), 0),
    ((WORD + STOP + USAGE + END).replace(b"\n", b"\r\n"), 11),
], ids=["finish", "done", "usage_tail", "usage_done", "full", "tool", "length",
        "final_stop_no_lf", "final_done_no_lf", "crlf"])
def test_complete_stream_is_forwarded_and_metered_once(chat, wire, tokens):
    # The upstream may split in the middle of a UTF-8 code point or an event boundary.
    j = wire.find("🌱".encode()) + 2 if "🌱".encode() in wire else 5
    result, log, recorded = chat(wire[:j], wire[j:j + 1], wire[j + 1:-2], wire[-2:])
    assert log["status"] == 200 and log["ttft_ms"] is not None
    assert wire in result and result.count(b"[DONE]") == wire.count(b"[DONE]")
    assert log["completion_tokens"] == tokens and len(recorded) == 1
    if tokens:
        assert recorded[0]["completion_tokens"] == tokens and log["prompt_tokens"] == 9


def test_stop_at_done_even_when_more_bytes_follow(chat):
    result, log, recorded = chat(WORD + USAGE + END + event({"usage": {"completion_tokens": 777}}))
    assert log["status"] == 200 and log["completion_tokens"] == 11
    assert result.endswith(END) and recorded[0]["completion_tokens"] == 11


def test_upstream_error_is_not_duplicated_or_logged_verbatim(chat):
    wire = WORD + event({"error": {"message": "upstream-internal"}}) + END
    result, log, recorded = chat(wire)
    assert wire in result and result.count(b'"error"') == 1
    assert log["status"] == 502 and "upstream-internal" not in log["error"] and not recorded


def test_end_marker_does_not_wait_for_socket_close(chat):
    # The model intentionally holds its connection open until the client finishes.
    release = Event()
    try:
        started = time.monotonic()
        result, log, recorded = chat(WORD + USAGE + END, release)
        assert time.monotonic() - started < 1.5
        assert result.endswith(END) and len(recorded) == 1 and log["status"] == 200
    finally:
        release.set()


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_each_possible_split_delivers_only_whole_events(newline):
    from cosmicvllm.stream_usage import CompletionStream

    events = [part.replace(b"\n", newline) for part in (ROLE, WORD, STOP, USAGE, END)]
    wire = b"".join(events)
    for i in range(len(wire) + 1):
        stats = CompletionStream(0)
        first = stats.feed(wire[:i])
        assert first in {b"".join(events[:n]) for n in range(len(events) + 1)}
        assert stats.first == (i >= len(events[0]) + len(events[1]))
        assert first + stats.feed(wire[i:]) == wire
        assert stats.tokens == 11 and stats.done and not stats.failure
        assert stats.feed(WORD) == b""


def test_unterminated_giant_frame_aborts_without_buffer_growth(monkeypatch):
    from cosmicvllm.stream_usage import CompletionStream

    monkeypatch.setattr(CompletionStream, "_limit", 1024)
    stats = CompletionStream(0)
    assert stats.feed(b"data: " + b"x" * 900) == b""
    assert stats.feed(b"x" * 200) == b""
    assert stats.failure and not stats.done and not stats._pending
    assert stats.feed(WORD + END) == b""


def test_immediate_retry_keeps_usage_and_partial_frames_separate(chat):
    broken, failure, attempts = chat(WORD + USAGE + b'data: {"choices":')
    assert WORD in broken and failure["status"] == 502 and not attempts
    ok, success, attempts = chat(choice("新的回复"), STOP + END)
    assert WORD not in ok and success["status"] == 200 and len(attempts) == 1
    assert failure["id"] != success["id"] and success["completion_tokens"] == 0
