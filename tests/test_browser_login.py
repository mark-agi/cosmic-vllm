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
NAVIGATION = {"Sec-Fetch-Site":"cross-site", "Sec-Fetch-Mode":"navigate", "Sec-Fetch-Dest":"document"}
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
@pytest.mark.parametrize("same_tab", [False, True])
@pytest.mark.parametrize("direct", [False, True])
def test_socket_port_is_used_for_login_and_exchange(tmp_path, site, same_tab, direct):
    origin = COSMIC_API_SITES[site]["origin"]
    setup = {}
    payload = data(origin)
    if direct:
        payload["agi_url"] = f"https://cosmicagi.cn/connect/desktop?site={site}#{STATE}"
    def post(url, **options):
        assert options["follow_redirects"] is False
        body = options["json"]
        assert body["redirect_uri"] == CALLBACK
        if url == origin + "/api/desktop-auth/start":
            setup.update(body)
            return httpx.Response(200, request=httpx.Request("POST", origin), json={"success": True, "data": payload})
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
    with patch("cosmicvllm.tunnel.account_transport.post_login", side_effect=post), patch("cosmicvllm.tunnel.CosmicTunnelManager.start") as expose:
        start = client.post("/api/account/oauth/start", json={"site": site, "return_to_app": same_tab}, headers={"Host": "localhost:1234"})
        assert start.status_code == 200, start.json().get("detail")
        poll = lambda state: client.post("/api/account/oauth/status", json={"state": state}).json()["status"]
        expected = payload.get("agi_url", payload["auth_url"])
        assert start.json()["auth_url"] == expected
        launch = lambda u, st=STATE: client.post("/api/account/oauth/status", json={"state": st, "launch_url": u}).json()
        assert launch(expected) == {"status":"pending","launch_allowed":not same_tab}
        assert launch(expected + "z") == {"status":"pending","launch_allowed":False}
        assert launch(expected, "w" * 43) == {"status":"expired"}
        if direct:
            assert not launch(payload["auth_url"])["launch_allowed"]
        assert poll(STATE) == "pending"
        assert poll("unrelated") == "expired"
        assert client.get("/callback", params={"state": "unrelated", "code": CODE}).status_code == 400
        callback = client.get("/callback", params={"state": STATE, "code": CODE},
                              headers={"Accept-Language": "en-US,en;q=0.8", **NAVIGATION}, follow_redirects=False)
        assert callback.headers["Cache-Control"] == "no-store"
        assert callback.headers["Referrer-Policy"] == "no-referrer"
        assert CODE not in callback.text and STATE not in callback.text
        if same_tab:
            assert callback.status_code == 303 and callback.headers["Location"] == "/"
        else:
            assert callback.status_code == 200 and "Signed in to Cosmic Factory" in callback.text
        assert poll(STATE) == "complete"
        assert launch(expected) == {"status":"complete","launch_allowed":False}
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
    with patch("cosmicvllm.tunnel.account_transport.post_login", side_effect=[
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


def local_login(tmp_path):
    return TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1:19841", client=("127.0.0.1", 12300))


def start_ok(origin=CN):
    return httpx.Response(200, request=httpx.Request("POST", origin), json={"success": True, "data": data(origin)})


@pytest.mark.parametrize("failure,expected,message", [
    (httpx.Response(451, text="<html>fake PRIVATE</html>"), 451, "站点"),
    (httpx.Response(403, text="PRIVATE"), 502, "授权未通过"),
    (httpx.Response(500, text="PRIVATE"), 502, "有效"),
    (httpx.ReadTimeout("PRIVATE"), 504, "超时"),
    (httpx.ConnectError("PRIVATE"), 502, "网络"),
])
def test_retry_revokes_old_attempt_even_if_new_open_fails(tmp_path, failure, expected, message):
    c = local_login(tmp_path)
    with patch("cosmicvllm.tunnel.account_transport.post_login", side_effect=[start_ok(), failure]) as send:
        assert c.post("/api/account/oauth/start", json={"site":"cn"}).status_code == 200
        r = c.post("/api/account/oauth/start", json={"site":"global"})
        assert r.status_code == expected and message in r.json()["detail"] and "PRIVATE" not in r.text
        assert c.get("/callback", params={"state": STATE, "code": CODE}).status_code == 400
        assert c.post("/api/account/oauth/status", json={"state":STATE}).json() == {"status":"expired"}
        assert send.call_count == 2


@pytest.mark.parametrize("error,reason", [
    (httpx.Response(451, text="private"), "site_region"), (httpx.Response(403), "denied"),
    (httpx.ConnectError("private"), "network"), (httpx.ReadTimeout("private"), "timeout"),
])
def test_exchange_preserves_error_class_without_replay(tmp_path, error, reason):
    c = local_login(tmp_path)
    with patch("cosmicvllm.tunnel.account_transport.post_login", side_effect=[start_ok(), error]) as send:
        assert c.post("/api/account/oauth/start", json={"site":"cn"}).status_code == 200
        for _ in range(2):
            assert c.get("/callback", params={"state": STATE, "code": CODE}).status_code == 400
        assert send.call_count == 2
        assert c.post("/api/account/oauth/status", json={"state":STATE}).json() == {"status":"failed", "reason":reason}


def test_cancel_is_local_and_exact(tmp_path):
    c = local_login(tmp_path)
    with patch("cosmicvllm.tunnel.account_transport.post_login", return_value=start_ok()) as send:
        assert c.post("/api/account/oauth/start", json={"site":"cn"}).status_code == 200
        lan = TestClient(c.app, client=("192.0.2.10",8888))
        assert lan.post("/api/account/oauth/cancel",json={"state":STATE}).status_code == 403
        assert c.post("/api/account/oauth/cancel",json={"state":CODE}).status_code == 200
        assert c.post("/api/account/oauth/status",json={"state":STATE}).json() == {"status":"pending"}
        for _ in range(2):
            assert c.post("/api/account/oauth/cancel",json={"state":STATE}).status_code == 200
        assert c.post("/api/account/oauth/status",json={"state":STATE}).json() == {"status":"expired"}
        assert c.get("/callback",params={"state":STATE, "code":CODE}).status_code == 400
        assert send.call_count == 1


@pytest.mark.parametrize("lang,title", [("zh-CN", "返回奇点工厂"), ("en-GB", "Back to Cosmic Factory")])
def test_in_tab_failure_returns_to_fixed_local_page(tmp_path, lang, title):
    c = TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1:19841", client=("127.0.0.1", 5555))
    with patch("cosmicvllm.api.start_cosmicapi_oauth", return_value={"state": STATE, "expires_at": time.time()+60}):
        assert c.post("/api/account/oauth/start", json={"site":"cn", "return_to_app":True}).status_code == 200
    with patch("cosmicvllm.api.exchange_cosmicapi_oauth", side_effect=ValueError("private_failure")):
        res = c.get("/callback", params={"code":CODE,"state":STATE}, headers={"Accept-Language":lang})
    assert res.status_code == 400 and title in res.text and 'href="/"' in res.text
    assert "private_failure" not in res.text and CODE not in res.text and STATE not in res.text
    assert not c.get("/api/account/status?brief=true").json()["logged_in"]


@pytest.mark.parametrize("overrides", [
    {"Sec-Fetch-Mode":"cors"}, {"Sec-Fetch-Dest":"iframe"}, {"Sec-Fetch-Dest":"image"},
    {"Origin":"https://third-party.invalid"}, {"Origin":"null"}, {"Forwarded":"for=192.0.2.22"},
    {"Sec-Fetch-Dest":""}, {"Sec-Fetch-Mode":""},
])
def test_external_callback_requires_local_top_level_navigation(tmp_path, overrides):
    c = TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1:19841", client=("127.0.0.1", 5555))
    r = c.get("/callback", params={"code":CODE,"state":STATE}, headers={**NAVIGATION, **overrides})
    assert r.status_code == 403


def test_browser_callback_is_local_single_use_and_scoped(tmp_path):
    app = create_app(data_dir=tmp_path)
    c = TestClient(app, base_url="http://127.0.0.1:19841", client=("127.0.0.1", 5555))
    lan = TestClient(app, base_url="http://127.0.0.1:19841", client=("192.0.2.2", 5556))
    path = "/callback?state=" + STATE + "&code=" + CODE
    assert lan.get(path, headers=NAVIGATION).status_code == 403
    assert c.post(path, headers=NAVIGATION).status_code == 403
    assert c.get("/api/account/status", headers=NAVIGATION).status_code == 403
    assert c.get("/api/account/gate-info", headers=NAVIGATION).status_code == 403
    assert c.get(path, headers=NAVIGATION).status_code == 400  # correct transport but absent session
    assert c.get(path, headers=[*NAVIGATION.items(),("Sec-Fetch-Dest","document")]).status_code == 403
    assert c.get("/", headers=NAVIGATION).status_code != 403

@pytest.mark.parametrize("site,origin", [("cn", CN), ("global", GL)])
def test_direct_login_is_exact_even_if_legacy_link_is_valid(site, origin):
    agi = f"https://cosmicagi.cn/connect/desktop?site={site}#{STATE}"
    raw = data(origin)
    assert _verified_login_url(site, dict(raw, agi_url=agi), CALLBACK) == agi
    other = "cn" if site == "global" else "global"
    for bad in (None, False, "", agi + " ", agi + "#", agi.replace("https:", "http:"),
                agi.replace(".cn/", ".cn:443/"), agi.replace(".cn/", ".cn.example/"),
                agi.replace(STATE, "w" * 43), agi.replace("=" + site, "=" + other),
                agi.replace("#", "&site=" + site + "#"), agi.replace("/connect", "/x/../connect")):
        with pytest.raises(ValueError):
            _verified_login_url(site, dict(raw, agi_url=bad), CALLBACK)


def test_oauth_start_does_not_deadlock_status_or_cancel(tmp_path):
    """_begin_login must not hold _authorization_lock while start_cosmicapi_oauth performs network I/O."""
    import threading
    from cosmicvllm.api import _manual_update

    c = local_login(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def slow_start(site, port):
        started.set()
        assert release.wait(timeout=5.0)
        return {
            "auth_url": CN + "/sign-in?" + urlencode({"mode": "login", "redirect": TARGET}),
            "state": STATE,
            "site": site,
            "origin": CN,
            "expires_at": time.time() + 300,
        }

    result_box = {}

    def run_start():
        result_box["resp"] = c.post("/api/account/oauth/start", json={"site": "cn"})

    with patch("cosmicvllm.api.start_cosmicapi_oauth", side_effect=slow_start):
        t = threading.Thread(target=run_start)
        t.start()
        assert started.wait(timeout=3.0)
        # Must respond immediately without blocking on slow_start
        t0 = time.monotonic()
        st = c.post("/api/account/oauth/status", json={"state": STATE})
        elapsed = time.monotonic() - t0
        assert st.status_code == 200
        assert st.json() == {"status": "expired"}
        assert elapsed < 1.0, f"oauth/status blocked for {elapsed:.2f}s while oauth/start was in flight"
        release.set()
        t.join(timeout=5.0)
        assert result_box["resp"].status_code == 200
        assert c.post("/api/account/oauth/status", json={"state": STATE}).json() == {"status": "pending"}

    # Verify _manual_update accepts both CosmicFactory-* (primary) and legacy CosmicVLLM-* filenames
    digest = "a" * 64
    for ed, key, kind, fn in (
        ("windows", "win32-x64", "nsis", "CosmicFactory-Windows-9.9.9-x64-Setup.exe"),
        ("windows", "win32-x64", "nsis", "CosmicVLLM-Windows-9.9.9-x64-Setup.exe"),
        ("macos", "darwin-arm64", "dmg", "CosmicFactory-macOS-9.9.9-arm64.dmg"),
        ("macos", "darwin-arm64", "dmg", "CosmicVLLM-macOS-9.9.9-arm64.dmg"),
    ):
        manifest = {
            "manualDownloads": {
                key: {
                    "manualOnly": True,
                    "automaticInstall": False,
                    "version": "9.9.9",
                    "kind": kind,
                    "filename": fn,
                    "sha256": digest,
                    "url": f"https://cosmicagi.cn/downloads/updates/{fn}",
                }
            }
        }
        parsed = _manual_update(manifest, ed)
        assert parsed is not None and parsed["filename"] == fn
