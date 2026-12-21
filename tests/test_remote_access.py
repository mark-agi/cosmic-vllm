"""Contract tests using only synthetic accounts on an in-process ASGI transport."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cosmicvllm import api
from cosmicvllm.remote_access import (
    RemoteAccess, IDLE_LIMIT, SESSION_MAX_AGE, MAX_SESSIONS, hash_password, check_password
)

TUNNEL = {"x-cosmic-tunnel-prefix": "/vllm-tunnel/controlqa"}
TEST_PASSWORD = "这个口令仅限离线测试用・12"
OTHER_PASSWORD = "New-测试口令 with spaces"
SET = "/api/account/dashboard-password"
LOGIN = "/api/account/remote-unlock"
LOCK = "/api/account/remote-lock"
STATE = "/api/runtime/status"
COOKIE = "cvllm_remote_session"


def synthetic(app, **kw):
    return TestClient(app, client=kw.pop("client", ("127.0.0.1", 5501)), **kw)


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **kw: {"gpus": [], "ram": {}})
    (tmp_path / "config.json").write_text(json.dumps({
        "cosmic_account": {"logged_in": True, "account_id": "user0", "site": "cn", "session_id": "session-never-export",
                           "channel": {"api_key": "private-channel"}},
        "api_key": "test-inference-key", "api_keys": [{"key": "test-other-key"}],
        "dashboard_pin": "012397", "tunnel_enabled": False, "auto_bind_cloud": False,
    }))
    return api.create_app(data_dir=tmp_path)


def signin(c, password=TEST_PASSWORD, headers=TUNNEL):
    r = c.post(LOGIN, headers=headers, json={"method": "password", "password": password})
    assert r.status_code == 200, r.text
    assert "HttpOnly" in r.headers["set-cookie"] and "Secure" in r.headers["set-cookie"]
    assert "SameSite=strict" in r.headers["set-cookie"]
    return r.cookies.get(COOKIE)


def authorized(value):
    return {**TUNNEL, "cookie": COOKIE + "=" + value}


def test_separate_browsers_rotate_and_lock(app, tmp_path):
    a, b = synthetic(app), synthetic(app)
    assert a.post(SET, json={"password": TEST_PASSWORD}).status_code == 200
    old_pin = a.post(LOGIN, headers=TUNNEL, json={"pin": "012397"})
    assert old_pin.status_code == 400
    assert b.get("/api/account/gate-info", headers=TUNNEL).json()["dashboard_auth"] == "password"
    x, y = signin(a), signin(b)
    assert x and y and x != y
    assert a.get(STATE, headers=authorized(x)).status_code == 200
    assert a.get(STATE, headers={**authorized(x), "x-cosmic-tunnel-prefix": "/vllm-tunnel/other"}).status_code == 401
    assert a.post(LOCK, headers=authorized(x)).status_code == 200
    assert a.get(STATE, headers=authorized(x)).status_code == 401
    assert b.get(STATE, headers=authorized(y)).status_code == 200
    assert a.post(SET, json={"password": OTHER_PASSWORD}).status_code == 200
    assert b.get(STATE, headers=authorized(y)).status_code == 401
    assert b.post(LOGIN, headers=TUNNEL, json={"method": "password", "password": TEST_PASSWORD}).status_code == 400
    assert signin(a, OTHER_PASSWORD)
    assert a.post("/api/account/dashboard-pin", json={"pin": "012397"}).status_code == 409
    config = tmp_path / "config.json"
    assert TEST_PASSWORD not in config.read_text() and OTHER_PASSWORD not in config.read_text()
    assert not list(tmp_path.glob(".config-*"))
    if os.name == "posix":
        assert (config.stat().st_mode & 0o077) == 0


def test_no_browser_secrets_returned_and_no_host_updates(app):
    c = synthetic(app)
    assert c.post(SET, json={"password": TEST_PASSWORD}).status_code == 200
    remote = authorized(signin(c))
    for path in ("/api/config", "/api/tunnel/status", "/api/account/status", "/api/account/gate-info"):
        r = c.get(path, headers=remote)
        assert r.status_code == 200
        assert "no-store" in r.headers.get("cache-control", "")
        assert not any(v in r.text for v in ("pbkdf2-", "session-never-export", "private-channel", "test-inference-key",
                                              "test-other-key", "012397", "dashboard_password_hash"))
    for path in ("/api/gateway/keys", "/api/account/dashboard-pin"):
        assert c.get(path, headers=remote).status_code == 403
    assert c.patch("/api/config", headers=remote, json={"tunnel_enabled": True}).status_code == 403
    for path in (SET, "/api/addons/install", "/api/engines/install", "/api/account/logout", "/api/tunnel/start",
                 "/api/system/clear-vram", "/api/plugins/companion-install", "/api/library/add-path"):
        assert c.post(path, headers=remote, json={}).status_code == 403
    r = c.patch("/api/config", json={"dashboard_password_hash": "", "dashboard_pin": "999999", "dashboard_pin_version": 3})
    assert r.status_code == 200 and "dashboard_password_hash" not in r.text
    assert c.get("/api/account/dashboard-pin").json()["dashboard_auth"] == "password"
    assert signin(c)


def test_key_for_deployment_never_lists_other_keys(app):
    c = synthetic(app)
    key = {**TUNNEL, "Authorization": "Bearer test-inference-key"}
    assert c.get(STATE, headers=key).status_code == 200
    assert c.get("/api/hardware", headers=key).status_code == 200
    for path in ("/api/gateway/keys", "/api/gateway/logs", "/api/runtime/logs", "/api/config"):
        assert c.get(path, headers=key).status_code == 401
    assert c.post("/api/media/engines/test/install", headers=key).status_code == 401


@pytest.mark.parametrize("headers", [
    {"origin": "null"}, {"origin": "https://third-party.invalid"},
    {"host": "not-local.invalid"}, {"x-cosmic-tunnel-prefix": "/plain-name"},
    {"x-cosmic-request-source": "tunnel"}, {"x-cosmic-tunnel-prefix": "/vllm-tunnel/a/b"},
    {**TUNNEL, "origin": "https://third-party.invalid"},
])
def test_reject_untrusted_browser_context(app, headers):
    c = synthetic(app)
    assert c.get("/api/config", headers=headers).status_code == 403
    assert c.post(SET, headers=headers, json={"password": TEST_PASSWORD}).status_code == 403


def test_synthetic_desktop_and_valid_relay(app):
    c = synthetic(app)
    valid = {"origin":"null", "sec-cosmic-desktop":"1"}
    assert c.get("/api/config", headers=valid).status_code == 200
    assert c.post(SET, headers=valid, json={"password": TEST_PASSWORD}).status_code == 200
    for origin in ("https://cosmicagi.online", "https://xn--api-o99fw79b.com", "https://cosmicapi.online"):
        assert signin(c, headers={**TUNNEL, "origin": origin})
    assert c.get(STATE, headers={"forwarded": "for=192.0.2.77"}).status_code == 401


def test_no_plaintext_password_to_lan(app):
    c = synthetic(app, client=("192.0.2.99", 5501))
    assert c.post(LOGIN, json={"pin": "012397"}).status_code == 403
    secure = synthetic(app, client=("192.0.2.99", 5501), base_url="https://dashboard.test")
    r = secure.post(LOGIN, json={"pin": "012397"})
    assert r.status_code == 200
    assert secure.get(STATE).status_code == 200
    assert secure.post(LOCK).status_code == 200
    assert secure.get(STATE).status_code == 401


def test_throttle_preserved_when_forwarded_addresses_change(app):
    c = synthetic(app)
    for k in range(6):
        hdrs = {**TUNNEL, "x-forwarded-for": f"192.0.2.{k+1}"}
        r = c.post(LOGIN, headers=hdrs, json={"pin": "000000"})
        assert r.status_code == (400 if k < 4 else 429)
    assert c.post(LOGIN, headers=TUNNEL, json={"pin":"012397"}).status_code == 429


@pytest.mark.parametrize("password", ["", "short", " " * 15, "123456789123456", "A" * 129])
def test_password_policy(app, password):
    c = synthetic(app)
    assert c.post(SET, json={"password": password}).status_code == 400


def test_salted_password():
    one, two = hash_password(TEST_PASSWORD), hash_password(TEST_PASSWORD)
    assert one != two and check_password(TEST_PASSWORD, one)
    assert not check_password(TEST_PASSWORD + " ", one)
    assert not check_password(TEST_PASSWORD, one + "X")
    assert not check_password(TEST_PASSWORD, "broken")


def test_elapsed_time_expiry_and_capacity():
    t = [1000.0]
    grants = RemoteAccess(lambda: t[0])
    key = grants.issue((1,))
    assert grants.check(key, (1,))
    t[0] += IDLE_LIMIT
    assert not grants.check(key, (1,))
    key = grants.issue((1,))
    for _ in range(SESSION_MAX_AGE // 600 - 1):
        t[0] += 600
        assert grants.check(key, (1,))
    t[0] += 600
    assert not grants.check(key, (1,))
    keys = [grants.issue((1,)) for _ in range(MAX_SESSIONS + 1)]
    assert not grants.check(keys[0], (1,)) and grants.check(keys[-1], (1,))
    assert not RemoteAccess().check(keys[-1], (1,))
    assert not grants.check(keys[-1], (2,))


def test_overlapping_attempts_do_not_evade_lockout():
    t = [1000.]
    grants = RemoteAccess(lambda: t[0])
    calls = []
    def bad(_):
        return grants.attempt("same", lambda: bool(calls.append(1)))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(bad, range(16)))
    assert results.count(429) == 12 and len(calls) == 5
    t[0] += 601.
    assert grants.attempt("same", lambda: True) == 200


def test_packaged_desktop_originless_read_requires_local_main_frame_marker(app, monkeypatch):
    c = synthetic(app, base_url="http://127.0.0.1:38933")
    marker = "f" * 64
    monkeypatch.setenv("COSMICVLLM_DESKTOP_HEADER", marker)
    headers = {"sec-fetch-site": "cross-site", "sec-fetch-mode": "cors", "sec-fetch-dest": "empty",
               "sec-cosmic-desktop": marker}
    for path in ("/api/account/status?brief=true", "/api/account/gate-info?brief=true"):
        assert c.get(path, headers=headers).status_code == 200
        for bad in ({"sec-cosmic-desktop": "0"}, {"origin": "https://other.invalid"},
                    {"sec-fetch-mode": "navigate"}, {"sec-fetch-dest": "iframe"},
                    {"x-forwarded-for": "192.0.2.17"}, {"origin": ""}):
            assert c.get(path, headers={**headers, **bad}).status_code == 403
    for bad in ["1", "e" * 64, "bad"]:
        assert c.post(SET, headers={**headers, "sec-cosmic-desktop":bad}, json={"password":TEST_PASSWORD}).status_code == 403
    assert c.post(SET, headers=headers, json={"password": TEST_PASSWORD}).status_code == 200
    assert c.get("/api/config", headers={**headers,"origin":"null"}).status_code == 200
    assert c.get("/api/config", headers={**headers,"origin":"null","sec-cosmic-desktop":"1"}).status_code == 403
    assert marker not in c.get("/api/health").text


def test_gateway_reports_launch_id_only_if_valid(app, monkeypatch):
    c = synthetic(app)
    monkeypatch.setenv("COSMICVLLM_DESKTOP_LAUNCH_ID", "invalid")
    assert "desktop_launch_id" not in c.get("/api/health").json()
    marker = "a" * 32
    monkeypatch.setenv("COSMICVLLM_DESKTOP_LAUNCH_ID", marker)
    assert c.get("/api/health").json()["desktop_launch_id"] == marker
