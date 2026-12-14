"""The desktop gateway is local by default, even after an upgrade from an old profile."""
import json
import sys
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from cosmicvllm import __main__ as cli
from cosmicvllm.api import create_app


@pytest.mark.parametrize("argv,host", [
    ([], "127.0.0.1"), (["serve"], "127.0.0.1"),
    (["serve", "--host", "0.0.0.0"], "0.0.0.0"),
])
def test_listener(argv, host, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["cosmicvllm", *argv])
    with mock.patch.object(cli, "create_app") as build, mock.patch.object(cli.uvicorn, "run") as run:
        cli.main()
    assert build.call_args.kwargs["gateway_host"] == run.call_args.kwargs["host"] == host


def test_upgrade_local_address(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"gateway_host":"0.0.0.0","cosmic_account":{"logged_in":True}}))
    app = create_app(data_dir=tmp_path, gateway_port=15483)
    with mock.patch("cosmicvllm.tunnel.get_lan_ips", return_value=["192.0.2.23"]):
        client = TestClient(app, client=("127.0.0.1", 50101))
        data = client.get("/api/tunnel/status").json()
        assert data["lan_ips"] == []
        assert data["lan_api_url"] == data["local_api_url"] == "http://127.0.0.1:15483/v1"


def test_remote_no_key_does_not_inherit_host(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"api_key":"","api_keys":[],"cosmic_account":{"logged_in":True}}))
    app = create_app(data_dir=tmp_path, gateway_host="0.0.0.0")
    lan = TestClient(app, client=("192.0.2.33", 50102))
    assert lan.get("/v1/models").status_code == 401
    assert lan.get("/api/config").status_code == 401
    local = TestClient(app, client=("127.0.0.1", 50103))
    assert local.get("/v1/models").status_code == 200
    with mock.patch("cosmicvllm.tunnel.get_lan_ips", return_value=["192.0.2.23"]):
        assert local.get("/api/tunnel/status").json()["lan_ips"] == ["192.0.2.23"]


def test_desktop_starts_only_on_loopback():
    text = (Path(__file__).parents[1] / "desktop/electron/main.ts").read_text()
    assert text.count('"serve", "--host", "127.0.0.1"') == 2
    assert '"0.0.0.0"' not in text
