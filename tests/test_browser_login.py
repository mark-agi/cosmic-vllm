"""Desktop login contract and callback regression checks. No live credentials."""
import base64
import hashlib
import json
import time
from urllib.parse import parse_qs, urlencode, urlsplit
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from cosmicvllm.api import create_app
from cosmicvllm.tunnel import (
    COSMIC_API_SITES,
    _verified_login_url,
    cancel_cosmicapi_oauth,
    exchange_cosmicapi_oauth,
    start_cosmicapi_oauth,
)

STATE = "a" * 43
CODE = "b" * 43
CALLBACK = "http://127.0.0.1:19841/callback"
TARGET = "/desktop-auth/complete?state=" + STATE
CN = "https://xn--api-o99fw79b.com"
GL = "https://cosmicapi.online"


def data(origin, mode="login"):
    return {
        "auth_url": origin + "/sign-in?" + urlencode({"mode": mode, "redirect": TARGET}),
        "state": STATE, "redirect_uri": CALLBACK, "expires_at": time.time() + 300,
    }


@pytest.fixture(autouse=True)
def reset_pending():
    cancel_cosmicapi_oauth()
    yield
    cancel_cosmicapi_oauth()


@pytest.mark.parametrize("site,issuer", [("cn", CN), ("global", GL), ("global", "https://cosmicapi.cn")])
def test_return_to_selected_origin_and_login_mode(site, issuer):
    url = urlsplit(_verified_login_url(site, data(issuer, "register"), CALLBACK))
    assert url.scheme + "://" + url.netloc == COSMIC_API_SITES[site]["origin"]
    assert url.path == "/sign-in"
    assert parse_qs(url.query) == {"mode": ["login"], "redirect": [TARGET]}


@pytest.mark.parametrize("value", [
    {"auth_url": GL + "/sign-in?redirect=" + TARGET},
    {"auth_url": "http://xn--api-o99fw79b.com" + TARGET},
    {"auth_url": CN + "/sign-in?redirect=//example.invalid/" + TARGET},
    {"auth_url": CN + "/sign-in?redirect=" + TARGET + "&redirect=" + TARGET},
    {"auth_url": CN + "/sign-in?redirect=" + TARGET + "&next=other"},
    {"auth_url": CN + TARGET + "#extra"},
    {"auth_url": CN + TARGET + "&state=" + STATE},
    {"state": "x" * 43},
    {"state": ""},
    {"redirect_uri": "http://127.0.0.1:1234/callback"},
])
def test_reject_invalid_handoff(value):
    with pytest.raises(ValueError):
        _verified_login_url("cn", {**data(CN), **value}, CALLBACK)


@pytest.mark.parametrize("site", ["cn", "global"])
def test_socket_port_is_used_for_login_and_exchange(tmp_path, site):
    origin = COSMIC_API_SITES[site]["origin"]
    setup = {}
    def post(url, **options):
        assert options["follow_redirects"] is False
        body = options["json"]
        assert body["redirect_uri"] == CALLBACK
        if url == origin + "/api/desktop-auth/start":
            setup.update(body)
            return httpx.Response(200, request=httpx.Request("POST", CN), json={"success": True, "data": data(origin)})
        assert url == origin + "/api/desktop-auth/exchange"
        assert body["code"] == CODE and body["state"] == STATE
        digest = hashlib.sha256(body["code_verifier"].encode()).digest()
        assert base64.urlsafe_b64encode(digest).decode().rstrip("=") == setup["code_challenge"]
        return httpx.Response(200, request=httpx.Request("POST", CN), json={"success": True, "data": {
            "user": {"id": 24, "username": "test-account"}, "access_token": "fixture",
        }})
    # The stored port stays at its default while the real server uses another port.
    api = create_app(data_dir=tmp_path)
    client = TestClient(api, base_url="http://127.0.0.1:19841", client=("127.0.0.1", 12300))
    with patch("cosmicvllm.tunnel.httpx.post", side_effect=post), patch("cosmicvllm.tunnel.CosmicTunnelManager.start") as expose:
        start = client.post("/api/account/oauth/start", json={"site": site}, headers={"Host": "localhost:1234"})
        assert start.status_code == 200, start.json().get("detail")
        poll = lambda state: client.post("/api/account/oauth/status", json={"state": state}).json()["status"]
        assert poll(STATE) == "pending"
        assert poll("unrelated") == "expired"
        assert client.get("/callback", params={"state": "unrelated", "code": CODE}).status_code == 400
        callback = client.get("/callback", params={"state": STATE, "code": CODE})
        assert callback.status_code == 200 and callback.headers["Cache-Control"] == "no-store"
        assert poll(STATE) == "complete"
        assert client.get("/callback", params={"state": STATE, "code": CODE}).status_code == 400
        account = client.get("/api/account/status?brief=true").json()["account"]
        assert account["site"] == site and account["account_id"] == "24"
        assert "session_cookie" not in account and "access_token" not in account
        assert "cosmic_account" not in client.get("/api/config").json()
        expose.assert_not_called()


@pytest.mark.parametrize("response", [
    httpx.Response(200, text="<html>not an API</html>"),
    httpx.Response(200, request=httpx.Request("POST", CN), json={"success": True, "data": {"user": {"id": 42}}}),
    httpx.Response(200, request=httpx.Request("POST", CN), json={"success": True, "data": {"access_token": "test-only"}}),
    httpx.Response(401, json={"message": "invalid"}),
    httpx.Response(308, headers={"Location": GL}),
])
def test_failed_exchange_cannot_open_workspace_or_replay(tmp_path, response):
    c = TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1:19841", client=("127.0.0.1", 12300))
    with patch("cosmicvllm.tunnel.httpx.post", side_effect=[
        httpx.Response(200, request=httpx.Request("POST", CN), json={"success": True, "data": data(CN)}), response,
    ]) as send:
        assert c.post("/api/account/oauth/start", json={"site": "cn"}).status_code == 200
        for _ in range(2):
            assert c.get("/callback", params={"state": STATE, "code": CODE}).status_code == 400
        assert send.call_count == 2
        assert c.post("/api/account/oauth/status", json={"state": STATE}).json()["status"] == "failed"
        assert not c.get("/api/health").json()["account_logged_in"]


def test_expiry_and_credential_free_entry(tmp_path):
    with patch("cosmicvllm.tunnel._auth_post", return_value=(data(CN), "")) as send:
        start_cosmicapi_oauth("cn", 19841)
        with patch("cosmicvllm.tunnel.time.time", return_value=time.time() + 400):
            with pytest.raises(RuntimeError):
                exchange_cosmicapi_oauth(CODE, STATE)
        assert send.call_count == 1
    app = create_app(data_dir=tmp_path)
    lan = TestClient(app, client=("192.0.2.10", 8888))
    assert lan.post("/api/account/oauth/start", json={"site": "cn"}).status_code == 403
    assert lan.get("/callback", params={"state": STATE, "code": CODE}).status_code == 403
    for ending in ["login-password", "login-token"]:
        assert lan.post("/api/account/" + ending, json={}).status_code == 403
        local = TestClient(app, client=("127.0.0.1", 8888))
        assert local.post("/api/account/" + ending, json={}).status_code == 400
    assert not json.loads((tmp_path / "config.json").read_text())["cosmic_account"]
