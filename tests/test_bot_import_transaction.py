"""Factory → Bots handoff using isolated, synthetic identities only."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cosmicvllm import api, bot_import as handoff, tunnel

IMPORT = "/api/integrations/cosmic-bot/import"
KEYS = "/api/gateway/keys"
PREFIX = {"x-cosmic-tunnel-prefix": "/vllm-tunnel/fixture"}
ORIGIN = "https://cosmicagi.online"
STATUS = dict(connected=True, relay_origin=ORIGIN, tunnel_id="fixture", api_url=ORIGIN + "/vllm-tunnel/fixture/v1")


@pytest.fixture
def env(tmp_path, monkeypatch):
    account = dict(logged_in=True, account_id="qa", session_id="fixture-a", access_token="synthetic", site="cn")
    initial = dict(cosmic_account=account, tunnel_enabled=False, auto_bind_cloud=False, tunnel_id="fixture",
                   api_key="primary-fixture", api_keys=[{"id":"old","key":"old-fixture"}])
    (tmp_path/"config.json").write_text(json.dumps(initial))
    root = tmp_path/"bots"
    monkeypatch.setattr(tunnel,"find_cosmic_bots_dir",lambda:root)
    monkeypatch.setattr(api,"get_hardware_snapshot",lambda **kw:{"gpus":[],"ram":{}})
    monkeypatch.setattr(api,"scan_library",lambda *args:[{"name":name} for name in ["Q", "Q", "R"]])
    return api.create_app(data_dir=tmp_path,gateway_port=33733),root


def local(app):
    return TestClient(app,client=("127.0.0.1",5512))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_real_private_write_and_independent_revocation(env):
    app,root = env
    root.mkdir()
    dest = root/"config.json"
    old = {"instances":{"else":{"driver":"fixture"}},"other":"原值"}
    dest.write_text(json.dumps(old))
    with local(app) as c:
        ok = c.post(IMPORT,json={"use_tunnel":False})
        assert ok.status_code == 200
        data = ok.json()
        assert data["config_synced"] and data["model_count"] == 2
        current = read(dest)
        assert current["other"] == "原值" and current["instances"]["else"] == old["instances"]["else"]
        saved = current["instances"][handoff.INSTANCE]["config"]
        assert saved["managedModels"] == ["Q","R"]
        assert saved["url"] == "http://127.0.0.1:33733/v1"
        secret = saved["key"]
        assert secret and secret not in ("primary-fixture","old-fixture") and secret not in ok.text
        assert "primary-fixture" not in str(data)
        provider = read(Path(data["provider_file"]))
        assert provider["apiKey"] == secret and provider["baseUrl"] == provider["remoteBaseUrl"] == saved["url"]
        assert read(Path(data["models_file"]))["default"] == "Q"
        assert read(next(root.glob("config.json.bak.cvllm.*"))) == old
        if os.name != "nt":
            assert all((f.stat().st_mode & 0o077) == 0 for f in root.rglob("*") if f.is_file())
        again = c.post(IMPORT,json={})
        assert again.status_code == 200 and saved == read(dest)["instances"][handoff.INSTANCE]["config"]
        keys = c.get(KEYS).json()["keys"]
        assert len(keys) == 2 and keys[0]["scope"] == "bot_chat" and keys[0]["key"] == secret
        headers = {**PREFIX,"Authorization":"Bearer "+secret}
        assert c.get("/v1/models",headers=headers).status_code == 200
        for path in ("/api/hardware","/api/library","/api/runtime/status",KEYS,"/v1/videos","/api/config"):
            assert c.get(path,headers=headers).status_code == 401
        for path in ("/api/runtime/eject",IMPORT,"/api/runtime/load",KEYS):
            assert c.post(path,headers=headers,json={}).status_code == 401
        assert c.delete(f"{KEYS}/{keys[0]['id']}").status_code == 200
        assert c.get("/v1/models",headers=headers).status_code == 401
        assert c.get(KEYS).json()["keys"] == [{"id":"old","key":"old-fixture"}]


def test_remote_same_id_and_configured_relay(env,monkeypatch):
    app,root = env
    monkeypatch.setattr(tunnel.CosmicTunnelManager,"status",lambda self:dict(STATUS))
    res=local(app).post(IMPORT,json={"use_tunnel":True})
    assert res.status_code == 200
    assert read(root/"config.json")["instances"][handoff.INSTANCE]["config"]["url"] == STATUS["api_url"]


@pytest.mark.parametrize("overrides",[
    {"connected":False},{"api_url":""},{"api_url":"http://example.invalid/v1"},
    {"relay_origin":"https://example.invalid","api_url":"https://example.invalid/vllm-tunnel/fixture/v1"},
    {"api_url":STATUS["api_url"]+"?extra=1"},
    {"tunnel_id":"another","api_url":ORIGIN+"/vllm-tunnel/another/v1"},
    {"tunnel_id":"../fixture"},{"relay_origin":"https://cosmicagi.cn"},
])
def test_no_silent_loopback_or_wrong_target(env,monkeypatch,overrides):
    app,root = env
    monkeypatch.setattr(tunnel.CosmicTunnelManager,"status",lambda self:{**STATUS,**overrides})
    with local(app) as c:
        assert c.post(IMPORT,json={"use_tunnel":True}).status_code == 409
        assert not root.exists()
        assert len(c.get(KEYS).json()["keys"]) == 1


@pytest.mark.parametrize("broken",['[','[]','null','{"instances":[]}',json.dumps({"instances":{handoff.INSTANCE:{"driver":"unrelated"}}})])
def test_invalid_config_never_overwritten(env,broken):
    app,root = env
    root.mkdir()
    dest=root/"config.json"
    dest.write_text(broken)
    with local(app) as c:
        assert c.post(IMPORT,json={}).status_code == 409
        assert dest.read_text()==broken and not (root/"providers/cosmicvllm.json").exists()
        assert len(c.get(KEYS).json()["keys"])==1


def test_rollback_on_last_replace_error(env,monkeypatch):
    app,root = env
    original=os.replace
    def fail(src,dst):
        if Path(dst)==root/"config.json":
            raise OSError("injected")
        return original(src,dst)
    monkeypatch.setattr(os,"replace",fail)
    with local(app) as c:
        assert c.post(IMPORT,json={}).status_code==500
        assert not list(root.rglob("*.json"))
        assert not list(root.rglob(".factory-import-*"))
        assert len(c.get(KEYS).json()["keys"])==1


def test_change_while_staging_is_preserved(env,monkeypatch):
    app,root=env
    real=handoff._stage
    def race(path,raw):
        if path==root/"config.json":
            path.write_text('{"other":"edit"}')
        return real(path,raw)
    monkeypatch.setattr(handoff,"_stage",race)
    assert local(app).post(IMPORT,json={}).status_code==409
    assert read(root/"config.json")=={"other":"edit"}
    assert not (root/"providers/cosmicvllm.json").exists()


def test_full_ring_keeps_all_existing_devices(env):
    app,root=env
    keys=[dict(id=str(i),key=f"fixture-{i}") for i in range(32)]
    app.state.owner_channel.store.update({"api_keys":keys})
    with local(app) as c:
        assert c.post(IMPORT,json={}).status_code==409
        assert c.post(KEYS,json={"name":"extra"}).status_code==409
        assert c.get(KEYS).json()["keys"]==keys and not root.exists()


@pytest.mark.parametrize("field,value", [("session_id","fixture-b"),("site","global"),("account_id","someone-else")])
def test_scope_ends_when_identity_changes(env,field,value):
    app,root=env
    store=app.state.owner_channel.store
    with local(app) as c:
        assert c.post(IMPORT,json={}).status_code==200
        old=(root/"config.json").read_bytes()
        key=c.get(KEYS).json()["keys"][0]["key"]
        headers={**PREFIX,"x-api-key":key}
        assert c.get("/v1/models",headers=headers).status_code==200
        store.update({"cosmic_account":{**store.config.cosmic_account,field:value}})
        assert c.get("/v1/models",headers=headers).status_code==401
        resp=c.post(IMPORT,json={})
        if field!="session_id":
            assert resp.status_code==409 and old==(root/"config.json").read_bytes()
        else:
            assert resp.status_code==200 and c.get(KEYS).json()["keys"][0]["key"]!=key


def test_parallel_clicks_keep_one_device_entry(env):
    app,root=env
    with ThreadPoolExecutor(max_workers=3) as pool:
        codes=list(pool.map(lambda _:local(app).post(IMPORT,json={}).status_code,range(6)))
    assert codes==[200]*6
    keys=local(app).get(KEYS).json()["keys"]
    assert len(keys)==2 and read(root/"config.json")["instances"][handoff.INSTANCE]["config"]["key"]==keys[0]["key"]


@pytest.mark.skipif(os.name=="nt", reason="POSIX filesystem")
def test_symlink_destination_is_refused(env):
    app,root=env
    other=root.parent/"live"
    other.mkdir()
    root.symlink_to(other,target_is_directory=True)
    assert local(app).post(IMPORT,json={}).status_code==409
    assert not list(other.iterdir())
