"""Account switching, sign-out and stale response tests using isolated identities."""
from __future__ import annotations

import base64
import json
import time
from unittest.mock import Mock

from fastapi.testclient import TestClient
import httpx
import pytest

from cosmicvllm import api

LOCAL = "http://127.0.0.1:19841"
STATE = "q" * 43
PIC = "data:image/png;base64," + base64.b64encode(b"local-qa-avatar").decode()


def principal(site="cn", ident="61", **kw):
    return dict(logged_in=True, auth_method="oauth", site=site,
                origin=api.COSMIC_API_SITES[site]["origin"],
                account_id=ident, username="qa-" + ident, access_token="local-only",
                session_id="test-session", logged_in_at=time.time(), auto_bind_cloud=False, **kw)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"cosmic_account":principal(),"tunnel_enabled":False}))
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **kw: {"gpus": [], "ram": {}})
    monkeypatch.setattr(api, "upload_cosmic_avatar", lambda *a,**kw: {"cloud_synced":False})
    unbind = Mock(return_value={"ok":True})
    monkeypatch.setattr(api, "unbind_cloud_compute_channel",unbind)
    from cosmicvllm import account_transport
    revoke = Mock(return_value=httpx.Response(200, json={"success":True,"data":{"revoked_sid":"test-session"}}))
    # Intercept the transport, preserving URL/header shaping and response validation.
    def respond(request):
        return revoke(str(request.url), follow_redirects=False)
    pool = httpx.Client(transport=httpx.MockTransport(respond), follow_redirects=False)
    monkeypatch.setattr(account_transport,"_client",lambda _:pool)
    app = api.create_app(data_dir=tmp_path)
    c = TestClient(app,base_url=LOCAL,client=("127.0.0.1",5001))
    def switch(new):
        monkeypatch.setattr(api,"start_cosmicapi_oauth",lambda *a:{"state":STATE,"expires_at":time.time()+50})
        monkeypatch.setattr(api,"exchange_cosmicapi_oauth",lambda *a:dict(new))
        assert c.post("/api/account/oauth/start",json={"site":new["site"]}).status_code == 200
        assert c.get("/callback",params={"code":"k"*43,"state":STATE}).status_code == 200
    yield c, switch, unbind, revoke, path
    pool.close()


def current(path):
    return json.loads(path.read_text())["cosmic_account"]


@pytest.mark.parametrize("site,identifier",[("cn","64"),("global","61"),("global","65")])
def test_cached_avatar_requires_site_and_owner(lab,site,identifier):
    c,switch,unbind,revoke,path=lab
    assert c.post("/api/account/avatar",json={"data_url":PIC}).status_code == 200
    photo=c.get("/api/account/avatar/local")
    assert photo.content == b"local-qa-avatar"
    switch(principal(site,identifier))
    assert c.get("/api/account/avatar/local").status_code == 404
    switch(principal())
    assert c.get("/api/account/avatar/local").content == photo.content
    assert "no-store" in photo.headers["cache-control"]


def test_unowned_legacy_avatar_never_assigned_to_next_login(lab):
    c,switch,_,_,path=lab
    (path.parent/"avatar.bin").write_bytes(b"old image, owner unknown")
    assert c.get("/api/account/avatar/local").status_code==404


@pytest.mark.parametrize("field",["name","avatar"])
@pytest.mark.parametrize("change",["logout","switch","reauth"])
def test_pending_writes_cannot_replace_newer_login(lab,monkeypatch,field,change):
    c,switch,_,_,path=lab
    def late(*args,**kw):
        if change=="logout":
            assert c.post("/api/account/logout").status_code==200
        else:
            switch(principal("global","99") if change=="switch" else principal())
        return {"display_name":"stale name","avatar_url":"old-image"}
    if field=="name":
        monkeypatch.setattr(api,"update_cosmic_display_name",late)
        res=c.put("/api/account/profile",json={"display_name":"stale name"})
    else:
        monkeypatch.setattr(api,"upload_cosmic_avatar",late)
        res=c.post("/api/account/avatar",json={"data_url":PIC})
    assert res.status_code==409
    state=current(path)
    if change=="logout":assert not state
    else:
        assert state.get("account_id")==("99" if change=="switch" else "61")
        assert not state.get("display_name") and not state.get("avatar_url")
        assert c.get("/api/account/avatar/local").status_code==404


def test_logout_first_clears_local_identity_then_revokes_only_its_session(lab):
    c,_,unbind,revoke,path=lab
    observed=[]
    def record(url,**kw):
        observed.append((url, not current(path),kw.get("follow_redirects")))
        return httpx.Response(200,json={"success":True,"data":{"revoked_sid":"test-session"}})
    revoke.side_effect=record
    assert c.post("/api/account/logout").json()["ok"]
    assert not current(path)
    unbind.assert_not_called()
    assert observed==[(api.COSMIC_API_SITES["cn"]["origin"]+"/api/user/auth/logout",True,False)]
    assert c.post("/api/account/logout").json()["ok"]
    assert revoke.call_count==1


def test_logout_handles_offline_legacy_and_revokes_remote_sessions(lab):
    c,switch,unbind,revoke,path=lab
    switch(principal(channel_bound=True))
    unbind.reset_mock()
    revoke.side_effect=httpx.ConnectError("offline")
    unbind.side_effect=TimeoutError("offline")
    assert c.post("/api/account/logout").status_code==200
    assert not current(path)
    unbind.assert_called_once()
    revoke.assert_called_once()


def test_do_not_send_legacy_session_to_another_origin(lab):
    c,switch,_,revoke,path=lab
    a=principal()
    a["origin"]="https://other.invalid"
    switch(a)
    assert c.post("/api/account/logout").status_code==200
    assert not current(path)
    revoke.assert_not_called()


@pytest.mark.parametrize("logged_in", [False, True])
def test_brief_gate_does_not_probe_gpus_or_disks_or_copy_old_bound_account(lab, monkeypatch, logged_in):
    c, _, _, _, _ = lab
    if not logged_in:
        assert c.post("/api/account/logout").status_code == 200
    probe = Mock(return_value={"gpus": [{"name": "fake-card"}], "ram": {}})
    monkeypatch.setattr(api, "get_hardware_snapshot", probe)
    fast = c.get("/api/account/gate-info?brief=true").json()
    probe.assert_not_called()
    assert fast["logged_in"] is logged_in
    assert fast["gpu_count"] == 0 and fast["bound_account"] is None
    assert fast["edition"] and fast["sites"]
    normal = c.get("/api/account/gate-info").json()
    assert normal["gpu_count"] == 1 and normal["gpu_name"] == "fake-card"


def test_brief_status_is_a_minimal_identity_and_account_schema_is_explicit(lab):
    c, switch, _, _, _ = lab
    switch(principal(email="private@example.invalid", nested={"secret": "private-value"},
                     opaque="private-value", refresh_token="private-value"))
    fast = c.get("/api/account/status?brief=true").json()
    assert fast["account"]["site"] == "cn" and fast["account"]["account_id"] == "61"
    assert not fast.get("dashboard_pin") and not fast.get("device_id")
    assert "private" not in json.dumps(fast)
    normal = c.get("/api/account/status").json()
    assert normal["account"]["email"] == "private@example.invalid"
    assert "private-value" not in json.dumps(normal)
