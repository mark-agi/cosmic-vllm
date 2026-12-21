"""Desktop account transport and stale-session regressions. No real network."""
import http.cookiejar
import ssl
import urllib.request
import urllib.error

import httpx
import pytest

from cosmicvllm import account_transport as transport
from cosmicvllm import tunnel

HOST = "https://cosmicapi.online"
OTHER = "https://xn--api-o99fw79b.com"


@pytest.fixture()
def simulated(monkeypatch):
    created, sent, queue = [], [], []
    client_factory = httpx.Client

    def handle(request):
        sent.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(request)
        return httpx.Response(*item)

    def factory(**kwargs):
        created.append(client_factory(transport=httpx.MockTransport(handle), **kwargs))
        return created[-1]

    monkeypatch.setattr(transport, "_clients", {})
    monkeypatch.setattr(httpx, "Client", factory)
    yield queue, sent, created
    transport.close_clients()
    assert all(client.is_closed for client in created)


def get(url=HOST + "/api/user/self", **headers):
    req = urllib.request.Request(url, headers=headers)
    with transport.open_account(req) as response:
        return response.read()


def login(action):
    return transport.post_login(HOST + "/api/desktop-auth/" + action, json={}, headers={}, timeout=12)


def account():
    return dict(origin=HOST, site="global", user_id=10, session_id="old",
                session_cookie="sid=old", access_token="test-only")


def test_pools_do_not_store_cookies(simulated):
    queue, sent, clients = simulated
    queue += [lambda _: httpx.Response(200, headers={"Set-Cookie": "sid=must-not-persist; Path=/; Secure"})]
    queue += [(200,), (200,), (200,)]
    get()
    get()
    get(Cookie="sid=second")
    get(OTHER + "/api/user/self")
    assert [r.headers.get("Cookie") for r in sent] == [None, None, "sid=second", None]
    assert len(clients) == 2
    assert all(len(c.cookies) == 0 for c in clients)


@pytest.mark.parametrize("url", ["http://cosmicapi.online/api/user/self", HOST + "/login",
                                 HOST + "/api/user/self#fragment", "https://other.invalid/api/user/self",
                                 "https://member@cosmicapi.online/api/user/self"])
def test_other_origins_are_never_contacted(simulated, url):
    with pytest.raises(ValueError):
        get(url)
    assert not simulated[1]


@pytest.mark.parametrize("status", [302, 401, 403, 451, 503])
def test_no_follow_and_no_repeat_of_http_failures(simulated, status):
    queue, sent, _ = simulated
    queue.append(lambda _: httpx.Response(status, headers={"Location": OTHER + "/api/user/self"}))
    with pytest.raises(urllib.error.HTTPError) as error:
        get()
    assert error.value.code == status
    assert len(sent) == 1


def test_only_start_retries_before_connect(simulated):
    queue, sent, _ = simulated
    queue += [httpx.ConnectTimeout("dial"), (200,), httpx.ConnectTimeout("dial")]
    assert login("start").status_code == 200
    with pytest.raises(httpx.ConnectTimeout):
        login("exchange")
    assert [r.url.path.rsplit("/", 1)[1] for r in sent] == ["start", "start", "exchange"]


@pytest.mark.parametrize("which", ["start", "get"])
def test_tls_rejection_is_final(simulated, which):
    queue, sent, _ = simulated
    failed = httpx.ConnectError("verify error")
    failed.__cause__ = ssl.SSLCertVerificationError()
    queue.append(failed)
    with pytest.raises((httpx.ConnectError, urllib.error.URLError)):
        login("start") if which == "start" else get()
    assert len(sent) == 1


def test_retry_only_interrupted_read(simulated):
    queue, sent, _ = simulated
    queue += [httpx.RemoteProtocolError("eof"), (200,), httpx.RemoteProtocolError("eof")]
    get()
    assert not tunnel.refresh_cosmic_session(account())
    assert [r.method for r in sent] == ["GET", "GET", "POST"]


@pytest.mark.parametrize("change", ["id", "sid", "site", "cookie", "issuer", "owner", "token"])
def test_cannot_apply_late_refresh_to_different_account(simulated, change):
    queue, sent, _ = simulated
    active = account()

    def reply(_):
        changes = {"sid": ("session_id", "replacement"), "site": ("site", "cn"),
                   "cookie": ("session_cookie", "sid=new"), "issuer": ("origin", OTHER),
                   "owner": ("user_id", 99), "token": ("access_token", "replacement")}
        if change in changes:
            key, val = changes[change]
            active[key] = val
        return httpx.Response(200, json={"success": True, "data": {
            "user_id": 78 if change == "id" else 10, "access_token": "late-credential"}})

    queue.append(reply)
    assert not tunnel.refresh_cosmic_session(active)
    assert active["access_token"] != "late-credential"
    assert len(sent) == 1


def test_matching_session_refresh(simulated):
    queue, sent, _ = simulated
    active = account()
    queue.append(lambda _: httpx.Response(200, json={"success": True,
                 "data": {"user_id": 10, "access_token": "new-token"}},
                 headers={"Set-Cookie": "sid=updated; HttpOnly; Secure"}))
    assert tunnel.refresh_cosmic_session(active)
    assert active["access_token"] == "new-token"
    assert "sid=updated" in active["session_cookie"]
    assert sent[0].headers["cookie"] == "sid=old"


def test_revoke_only_our_site_and_desktop_session(simulated):
    queue, sent, _ = simulated
    assert not tunnel.revoke_cosmic_session(dict(account(), origin=OTHER))
    assert not tunnel.revoke_cosmic_session(dict(account(), auth_method="api_key"))
    assert not sent
    for revoked in ["unrelated", "old"]:
        queue.append(lambda _: httpx.Response(200, json={"success": True, "data": {"revoked_sid": revoked}}))
        assert tunnel.revoke_cosmic_session(account()) is (revoked == "old")
        assert str(sent[-1].url) == HOST + "/api/user/auth/logout"
    assert len(sent) == 2


@pytest.mark.parametrize("site,origin,expected", [
    ("global", "https://cosmicapi.cn", HOST),
    ("cn", "https://cosmicapi.cn", "https://cosmicapi.cn"),
    ("global", OTHER, OTHER),
    ("cn", OTHER, OTHER),
    ("global", HOST, HOST),
])
def test_only_old_international_config_moves_to_canonical_origin(tmp_path, site, origin, expected):
    import json
    from cosmicvllm.config import ConfigStore

    active = dict(account(), site=site, origin=origin)
    (tmp_path / "config.json").write_text(json.dumps({"cosmic_account": active}))
    loaded = ConfigStore(tmp_path).config.cosmic_account
    assert loaded == dict(active, origin=expected)
