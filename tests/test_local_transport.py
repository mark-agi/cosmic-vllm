"""Exercise connection-pool setup without a model, an account or any network call."""
from fastapi.testclient import TestClient
from cosmicvllm import api


def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **kw: {})
    from cosmicvllm.remote_channel import DeviceChannel
    monkeypatch.setattr(DeviceChannel, "start", lambda self: None)
    return api.create_app(data_dir=tmp_path)


def test_local_pool_ready_before_chat_and_closed_with_loop(tmp_path, monkeypatch):
    app = isolated(tmp_path, monkeypatch)
    created = []
    factory = api.httpx.AsyncClient
    def observe(*a, **kw):
        client = factory(*a, **kw)
        assert not kw["trust_env"] and not kw["follow_redirects"]
        created.append(client)
        return client
    monkeypatch.setattr(api.httpx, "AsyncClient", observe)
    for expected in (1, 2):
        with TestClient(app, client=("127.0.0.1", 55000)) as client:
            assert len(created) == expected and not created[-1].is_closed
            assert client.get("/api/health").status_code == 200
            assert len(created) == expected
        assert all(c.is_closed for c in created)


def test_local_pool_init_error_does_not_break_health(tmp_path, monkeypatch):
    app = isolated(tmp_path, monkeypatch)
    attempts = []
    def unavailable(*a, **kw):
        attempts.append(1)
        raise OSError("unavailable")
    monkeypatch.setattr(api.httpx, "AsyncClient", unavailable)
    with TestClient(app, client=("127.0.0.1", 55000)) as client:
        assert client.get("/api/health").status_code == 200
        assert len(attempts) == 1
