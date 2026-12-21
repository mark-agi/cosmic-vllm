"""Isolated host/relay tests. No real identities, internet services or GPUs."""
import asyncio
import json
import time
import secrets
import urllib.error
import urllib.request
from unittest.mock import Mock, AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from cosmicvllm import api, downloads
from cosmicvllm.remote_access import hash_password
from cosmicvllm.remote_channel import enrollment, identity, ORIGINS, OPS

SECRET = "synthetic-password-19"
ACTOR = "a"*36
OTHER = "b"*36
PASSWORD = "/api/account/dashboard-password"
CONTROL = "/api/companion/remote"
TUNNEL = {"x-cosmic-tunnel-prefix": "/vllm-tunnel/test19"}
ACCOUNT = {"account_id":"abc","session_id":"first","site":"cn","access_token":"fake-access",
           "logged_in":True,"logged_in_at":12,"email":"hidden@example.invalid",
           "channel":{"api_key":"do-not-leak"},"session_cookie":"also-private"}


@pytest.fixture
def app(tmp_path,monkeypatch):
    monkeypatch.setattr(api,"get_hardware_snapshot",lambda **kw:{"gpus":[],"ram":{},"hostname":"private-computer"})
    (tmp_path/"config.json").write_text(json.dumps({"cosmic_account":ACCOUNT,
              "api_key":"never-show-this","tunnel_enabled":False,"auto_bind_cloud":False}))
    return api.create_app(data_dir=tmp_path)


@pytest.fixture
def host(app):
    h=app.state.owner_channel
    h.store.update({"dashboard_password_hash":hash_password(SECRET)})
    h.store.update({"channel_owner":identity(h.store.config)})
    h.active=enrollment(h.store.config)
    return h


def local(app):
    return TestClient(app,client=("127.0.0.1",45131))


def work(op,params=None,actor=ACTOR,**kw):
    return {**dict(op=op,args=params if params is not None else {},client=actor,
             id=secrets.token_hex(24),deadline=int(time.time())+710),**kw}


async def grant(h,actor=ACTOR):
    result=await h.handle(h.active,work("unlock",{"password":SECRET},actor))
    assert result==("done",{})


def test_disabled_until_consent(app):
    c=local(app)
    d=c.get(CONTROL).json()
    assert (d["online"],d["enabled"],d["ready"])==(False,False,False)
    assert c.post(CONTROL,json={"enabled":True}).status_code==409
    assert c.post(PASSWORD,json={"password":SECRET}).status_code==200
    assert c.get(CONTROL).json()["ready"]
    assert c.post(CONTROL,json={"enabled":True,"label":"A\nB"}).status_code==400
    assert c.post(CONTROL,json={"enabled":True,"label":"好"*90}).status_code==400
    assert c.post(CONTROL,json={"enabled":True,"label":"A\u202eexe"}).status_code==400
    status=c.get("/api/account/status").text
    for marker in ("do-not-leak","fake-access","never-show-this","also-private","first"):
        assert marker not in status
    for route in ("/api/account/gate-info","/api/account/status"):
        r=c.get(route,headers=TUNNEL)
        assert r.status_code==200
        for marker in ["private-computer","hidden@","example.invalid","abc","fake-access"]:
            assert marker not in r.text
    assert c.post(CONTROL,json={"enabled":True},headers=TUNNEL).status_code in {401,403}
    assert not c.get(CONTROL).json()["enabled"]


@pytest.mark.parametrize("which,value",[("site","global"),("account_id","new"),
  ("session_id","other"),("logged_in_at",13),("logged_in",False),("access_token",""),("site","non-site")])
def test_never_inherit_consent(host,which,value):
    assert host.status()["enabled"]
    host.store.update({"cosmic_account":{**ACCOUNT,which:value}})
    assert not host.status()["enabled"] and not host.status()["online"]


@pytest.mark.asyncio
async def test_password_does_not_unlock_others_and_screen_locks(host):
    h=host
    assert await h.handle(h.active,work("summary"))==("locked",{})
    bad=work("unlock",{"password":"fake-password-x"})
    assert await h.handle(h.active,bad)==("denied",{})
    assert "fake-password-x" not in str(bad)
    await grant(h)
    assert await h.handle(h.active,work("summary",actor=OTHER))==("locked",{})
    slot=work("summary")
    code,r=await h.handle(h.active,slot.copy())
    assert code=="done"
    for marker in ["never-show-this","do-not-leak","fake-access","hidden@","also-private",SECRET]:
        assert marker not in str(r)
    assert await h.handle(h.active,slot)==("denied",{})
    await grant(h,OTHER)
    assert await h.handle(h.active,work("lock"))==("done",{})
    assert await h.handle(h.active,work("summary"))==("locked",{})
    assert (await h.handle(h.active,work("summary",actor=OTHER)))[0]=="done"
    old=h.active
    h.revoke()
    assert not h._sessions
    assert await h.handle(old,work("summary",actor=OTHER))==("denied",{})


@pytest.mark.asyncio
async def test_revoke_during_response(host):
    h=host
    await grant(h)
    async def delayed(*_):
        h.revoke()
        return {"private":True}
    h.invoke=delayed
    assert await h.handle(h.active, work("summary"))==("denied",{})


@pytest.mark.asyncio
async def test_strict_actions(host):
    h=host
    await grant(h)
    for x in [work("summary",deadline=0),work("summary",deadline=4102444800),work("summary",actor=""),
        work("summary",id=""),work("summary",{"url":"https://example.invalid"}),work("shell"),
        work("start",{"mode":"fast","choice_id":"bad","confirm_cpu":"no"}),
        work("start",{"mode":"fast","choice_id":"a"*24,"confirm_cpu":False}),
        work("stop",{"slot":"../../"}),work("ask",{"text":" "}),work("ask",{"text":"a"*8193}),
        work("lock",{"path":"/test"}),work("unlock",{"password":SECRET,"actor":ACTOR})]:
        assert await h.handle(h.active,x)==("denied",{})


@pytest.mark.asyncio
async def test_poll_and_disable(app):
    h=app.state.owner_channel
    opened=asyncio.Event()
    events=[]
    registration={"id":"f"*48,"key":"d"*48}
    todo=[work("summary"),work("unlock",{"password":SECRET}),work("summary"),work("lock")]
    async def wire(req):
        assert str(req.url).startswith(ORIGINS["cn"]+"/api/remote/v1/")
        data=json.loads(req.content)
        assert "never-show-this" not in str(data)
        assert SECRET not in str(data) and "do-not-leak" not in str(data)
        assert req.headers["authorization"]=="Bearer fake-access"
        op=req.url.path.rsplit("/",1)[-1]
        if op != "close":
            timeout = req.extensions["timeout"]
            assert timeout["connect"] == (30 if op == "open" else 8)
            assert timeout["read"] == 30 and timeout["write"] == 8
        if op=="open":
            assert data["ops"]==list(OPS) and set(data)=={"kind","name","os","ops"}
            return httpx.Response(200,json=registration)
        assert data["id"]==registration["id"] and data["key"]==registration["key"]
        if op=="next":
            if todo: return httpx.Response(200,json={"work":todo.pop(0)})
            opened.set()
            await asyncio.sleep(35)
        if op=="complete":events.append(data["status"])
        if op=="close":events.append("closed")
        return httpx.Response(200,json={"ok":True})
    h.transport=httpx.MockTransport(wire)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app),base_url="http://127.0.0.1") as c:
        assert (await c.post(PASSWORD,json={"password":SECRET})).status_code==200
        try:
            assert (await c.post(CONTROL,json={"enabled":True})).json()["enabled"]
            await asyncio.wait_for(opened.wait(),5)
            assert (await c.get(CONTROL)).json()["online"]
            assert not (await c.post(CONTROL,json={"enabled":False})).json()["enabled"]
        finally:
            await h.close()
    assert events==["locked","done","done","done","closed"]


@pytest.mark.asyncio
async def test_token_refresh_and_redirect_rejection(host):
    old=host.active
    def renew(current):
        host.store.update({"cosmic_account":{**current,"access_token":"fake-access-2"}})
        return True
    host.renew=renew
    replies=[401,200,302]
    def wire(req):
        assert req.url.raw_host==b"xn--api-o99fw79b.com"
        assert req.headers["authorization"]==("Bearer fake-access" if len(replies)==3 else "Bearer fake-access-2")
        return httpx.Response(replies.pop(0),headers={"Location":"https://example.invalid"},json={"ok":True})
    async with httpx.AsyncClient(transport=httpx.MockTransport(wire)) as client:
        assert (await host._post(client,old,"next",{}))["ok"]
        with pytest.raises(httpx.HTTPStatusError):
            await host._post(client,old,"open",{})
    assert not replies


@pytest.mark.parametrize("code",[301,302,303,307,308,401,429,500])
def test_do_not_repeat_login_post_or_redirect(code,monkeypatch):
    req=urllib.request.Request("https://cosmicapi.online/api/user/auth/refresh",data=b"{}",headers={"Cookie":"fake"})
    failure=urllib.error.HTTPError(req.full_url,code,"reject",{},None)
    a=Mock();b=Mock()
    a.open.side_effect=b.open.side_effect=failure
    monkeypatch.setattr(downloads,"_AUTH_DIRECT",a)
    monkeypatch.setattr(downloads,"_AUTH_SYSTEM",b)
    with pytest.raises(urllib.error.HTTPError):
        downloads.open_url_resilient(req)
    assert a.open.call_count+b.open.call_count==1
    assert downloads._FixedEndpoint().redirect_request(req,None,code,"",{},"https://example.invalid") is None


@pytest.mark.asyncio
async def test_slow_disconnect_returns_control_and_never_revives_old_grants(host):
    h=host
    parked,closing,received,new = (asyncio.Event() for _ in range(4))
    registrations=[{"id":x*48,"key":("b" if x=="1" else "d")*48} for x in "12"]
    withdrawals=[]
    async def wire(req):
        op=req.url.path.rsplit("/",1)[-1]
        args=json.loads(req.content)
        if op=="open":return httpx.Response(200,json=registrations.pop(0))
        if op=="next":
            (parked if args["id"].startswith("1") else new).set()
            await asyncio.sleep(40)
        assert op=="close"
        withdrawals.append((args,req.headers["Authorization"],req.extensions["timeout"]["connect"]))
        if args["id"].startswith("1"):
            closing.set()
            await received.wait()
        return httpx.Response(200,json={})
    h.transport=httpx.MockTransport(wire)
    h.start()
    try:
        await asyncio.wait_for(parked.wait(),2)
        await grant(h)
        old=h.active
        h.store.update({"cosmic_account":{**ACCOUNT,"access_token":"same-person-refreshed"}})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=h.app),base_url="http://127.0.0.1") as c:
            r=await asyncio.wait_for(c.post(CONTROL,json={"enabled":False}),1.3)
            assert r.status_code==200
            await asyncio.wait_for(closing.wait(),1)
            assert not h._sessions and not h._current(old)
            assert r.json()["disconnecting"] and not r.json()["online"] and not r.json()["enabled"]
            # An in-flight exit notification cannot revoke a newer registration.
            assert (await c.post(CONTROL,json={"enabled":True})).status_code==200
            await asyncio.wait_for(new.wait(),1)
            await grant(h)
            await asyncio.sleep(2.1)
            assert h.status()["disconnecting"]
            received.set()
            for _ in range(30):
                if not h.status()["disconnecting"]:break
                await asyncio.sleep(.02)
            assert not h.status()["disconnecting"] and h.status()["online"] and h._sessions
            assert h.online_id=="2"*48
    finally:
        received.set()
        await h.close()
    assert len(withdrawals)==2
    assert withdrawals[0][0]=={"id":"1"*48,"key":"b"*48}
    assert withdrawals[0][1]=="Bearer same-person-refreshed"
    assert 25<=withdrawals[0][2]<=32
    assert not h.status()["disconnect_unconfirmed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status",[302,401,500,200])
async def test_retirement_stays_with_original_issuer_and_signals_failure(host,status):
    h=host
    parked=asyncio.Event()
    departed=[]
    async def wire(req):
        op=req.url.path.rsplit("/",1)[-1]
        if op=="open":return httpx.Response(200,json={"id":"a"*48,"key":"c"*48})
        if op=="next":
            parked.set()
            await asyncio.sleep(40)
        assert op=="close"
        departed.append((req.url.host,req.headers["authorization"]))
        return httpx.Response(status,json={},headers={"location":"https://example.invalid"})
    h.transport=httpx.MockTransport(wire)
    h.start()
    try:
        await asyncio.wait_for(parked.wait(),2)
        h.store.update({"cosmic_account":{**ACCOUNT,"site":"global","access_token":"other-person","account_id":"991"}})
    finally:
        await h.close()
    assert departed==[(httpx.URL(ORIGINS["cn"]).host,"Bearer fake-access")]
    assert h.status()["disconnect_unconfirmed"]==(status!=200)
    assert not h.status()["online"] and not h.status()["disconnecting"] and not h._sessions


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,retries", [
    (httpx.ConnectError, 1), (httpx.ConnectTimeout, 1),
    (httpx.ReadTimeout, 0), (httpx.WriteError, 0), (httpx.RemoteProtocolError, 0)])
async def test_close_connection_retry_only_before_write(host, failure, retries):
    scope=host.active
    before=dict(host.store.config.cosmic_account)
    reg={"id":"f"*48,"key":"d"*48}
    sent=[]
    async def wire(req):
        assert str(req.url)==ORIGINS["cn"]+"/api/remote/v1/close"
        assert json.loads(req.content)==reg
        sent.append(req.method)
        if len(sent)==1:raise failure("connection unavailable")
        return httpx.Response(200,json={})
    async with httpx.AsyncClient(transport=httpx.MockTransport(wire)) as client:
        await host._withdraw(client,scope,before,reg)
    assert sent==["POST"]*(1+retries)
    assert host.status()["disconnect_unconfirmed"]==(not retries)


@pytest.mark.asyncio
async def test_do_not_renew_a_revoked_login(host):
    host.renew=Mock(return_value=True)
    scope=host.active
    def wire(_):
        host.revoke()
        return httpx.Response(401)
    async with httpx.AsyncClient(transport=httpx.MockTransport(wire)) as client:
        with pytest.raises(PermissionError):
            await host._post(client,scope,"next",{})
    host.renew.assert_not_called()
