from __future__ import annotations

import io
import json
import subprocess
import time
import urllib.error
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from cosmicvllm.api import create_app
from cosmicvllm.config import (
    CosmicConfig,
    resolve_relay_origins,
    resolve_tunnel_ws_candidates,
)
from cosmicvllm.hub import _hf_candidate_bases, list_github_files
from cosmicvllm.media_studio import MediaStudioManager
from cosmicvllm.tunnel import (
    _PREFERRED_SITE_CACHE,
    bind_cloud_compute_channel,
    detect_preferred_site,
    fetch_cosmic_profile,
    login_cosmicapi_with_password,
    unbind_cloud_compute_channel,
    update_cosmic_display_name,
    upload_cosmic_avatar,
)


class _DummyHTTPResp:
    def __init__(self, body: dict | list | bytes, status: int = 200, content_type: str = "application/json", set_cookies: list[str] | None = None):
        self.status = status
        self._raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self._bio = io.BytesIO(self._raw)
        self._set_cookies = list(set_cookies or [])
        self._ct = content_type
        self.headers = self

    def get(self, key: str, default: str | None = None) -> str | None:
        if key.lower() == "content-type":
            return self._ct
        return default

    def get_all(self, key: str) -> list[str]:
        if key.lower() == "set-cookie":
            return list(self._set_cookies)
        return []

    def read(self, n: int = -1) -> bytes:
        return self._bio.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_cny_7x_balance_and_used_quota_vs_global_usd():
    # Live Niulai /api/status returns quota_per_unit=500000, quota_display_type="CNY", usd_exchange_rate=7 (no currency_symbol)
    def fake_open(req, timeout=10):
        url = req.full_url
        if url.endswith("/api/status"):
            if "xn--api-o99fw79b.com" in url:
                return _DummyHTTPResp({
                    "success": True,
                    "data": {
                        "quota_per_unit": 500000,
                        "quota_display_type": "CNY",
                        "usd_exchange_rate": 7,
                    },
                })
            return _DummyHTTPResp({
                "success": True,
                "data": {
                    "quota_per_unit": 500000,
                    "quota_display_type": "USD",
                    "usd_exchange_rate": 7,
                },
            })
        if url.endswith("/api/user/self"):
            # quota = 5,000,000 ($10 USD = ¥70 CNY); used_quota = 1,000,000 ($2 USD = ¥14 CNY)
            return _DummyHTTPResp({
                "success": True,
                "data": {
                    "id": 7,
                    "username": "niulai-user",
                    "display_name": "Niulai User",
                    "quota": 5_000_000,
                    "used_quota": 1_000_000,
                },
            })
        return _DummyHTTPResp({"success": False})

    with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=fake_open):
        cn_acc = {"site": "cn", "access_token": "tok-cn", "account_id": "7", "username": "niulai-user"}
        cn_prof = fetch_cosmic_profile(cn_acc)
        assert cn_prof["currency"] == "¥"
        assert cn_prof["currency_code"] == "CNY"
        assert cn_prof["usd_exchange_rate"] == 7.0
        assert cn_prof["balance_amount"] == 70.0
        assert cn_prof["used_amount"] == 14.0
        assert cn_prof["wallet_url"] == "https://xn--api-o99fw79b.com/wallet"

        # Global USD site MUST remain 1x raw USD (100% preserved)
        gl_acc = {"site": "global", "access_token": "tok-gl", "account_id": "7", "username": "global-user"}
        gl_prof = fetch_cosmic_profile(gl_acc)
        assert gl_prof["currency"] == "$"
        assert gl_prof["currency_code"] == "USD"
        assert gl_prof["balance_amount"] == 10.0
        assert gl_prof["used_amount"] == 2.0

    # Offline / missing usd_exchange_rate fallback for CN defaults to 7.0x on cached_quota too
    with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=RuntimeError("offline")):
        cn_cached = {
            "site": "cn",
            "account_id": "7",
            "username": "niulai-user",
            "cached_quota": 500_000,
            "cached_used_quota": 250_000,
        }
        prof_off = fetch_cosmic_profile(cn_cached)
        assert prof_off["currency"] == "¥"
        assert prof_off["currency_code"] == "CNY"
        assert prof_off["usd_exchange_rate"] == 7.0
        assert prof_off["balance_amount"] == 7.0
        assert prof_off["used_amount"] == 3.5


def test_cn_tunnel_and_cloud_relay_origin_selection_and_failover():
    # CN defaults prioritize xn--api-o99fw79b.com -> cosmicagi.cn -> cosmicagi.online
    cn_origins = resolve_relay_origins("cn", "https://cosmicagi.online")
    assert cn_origins == [
        "https://xn--api-o99fw79b.com",
        "https://cosmicagi.cn",
        "https://cosmicagi.online",
    ]
    cn_ws = resolve_tunnel_ws_candidates("cn", "wss://cosmicagi.online/vllm-tunnel/_ws", "https://cosmicagi.online")
    assert cn_ws[0] == ("wss://xn--api-o99fw79b.com/vllm-tunnel/_ws", "https://xn--api-o99fw79b.com")
    assert cn_ws[1] == ("wss://cosmicagi.cn/vllm-tunnel/_ws", "https://cosmicagi.cn")
    assert cn_ws[2] == ("wss://cosmicagi.online/vllm-tunnel/_ws", "https://cosmicagi.online")

    # Global defaults keep cosmicagi.online first (100% preserved)
    gl_origins = resolve_relay_origins("global", "https://cosmicagi.online")
    assert gl_origins[0] == "https://cosmicagi.online"
    gl_ws = resolve_tunnel_ws_candidates("global", "wss://cosmicagi.online/vllm-tunnel/_ws", "https://cosmicagi.online")
    assert gl_ws[0] == ("wss://cosmicagi.online/vllm-tunnel/_ws", "https://cosmicagi.online")

    # Custom relay origin is preserved exclusively
    assert resolve_relay_origins("cn", "http://127.0.0.1:9999") == ["http://127.0.0.1:9999"]

    # Automatic failover on bind_cloud_compute_channel: CN tries xn--api-o99fw79b.com first, then cosmicagi.cn
    seen_urls: list[str] = []

    def fake_failover(req, timeout=12):
        seen_urls.append(req.full_url)
        if "xn--api-o99fw79b.com" in req.full_url:
            raise RuntimeError("primary timeout")
        return _DummyHTTPResp({"ok": True, "channel": {"base_url": "https://cosmicagi.cn/vllm-tunnel/abc/v1"}})

    with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=fake_failover):
        res = bind_cloud_compute_channel(
            relay_origin="https://cosmicagi.online",
            account={"site": "cn", "account_id": "42", "username": "cn42"},
            device_id="dev-1",
            machine_name="rig-1",
            dashboard_url="https://xn--api-o99fw79b.com/vllm-tunnel/abc/",
            base_url="https://xn--api-o99fw79b.com/vllm-tunnel/abc/v1",
            api_key="sk-test",
            models=["qwen"],
            active_model="qwen",
            tunnel_id="abc",
            gpu_summary="1x RTX 4090",
        )
    assert res["ok"] is True
    assert seen_urls == [
        "https://xn--api-o99fw79b.com/vllm-cloud/bind",
        "https://cosmicagi.cn/vllm-cloud/bind",
    ]


def test_unbind_cloud_compute_channel_includes_site_and_switch_site_unbinds_previous(tmp_path):
    captured_reqs: list[tuple[str, dict]] = []

    def fake_open(req, timeout=12):
        body = json.loads(req.data.decode("utf-8")) if req.data else {}
        captured_reqs.append((req.full_url, body))
        return _DummyHTTPResp({"ok": True})

    with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=fake_open):
        unbind_cloud_compute_channel(
            relay_origin="https://cosmicagi.online",
            account_id="42",
            device_id="dev-1",
            tunnel_secret="sec-1",
            site="cn",
        )

    assert len(captured_reqs) == 1
    assert captured_reqs[0][0] == "https://xn--api-o99fw79b.com/vllm-cloud/unbind"
    assert captured_reqs[0][1]["site"] == "cn"
    assert captured_reqs[0][1]["account_id"] == "42"

    # Verify /callback after switching from Global -> CN unbinds Global (#42) BEFORE binding CN (#42)
    (tmp_path / "config.json").write_text(
        json.dumps({
            "device_id": "dev-switch",
            "cosmic_account": {
                "logged_in": True,
                "site": "global",
                "account_id": "42",
                "username": "global42",
                "channel_bound": True,
            },
        }),
        encoding="utf-8",
    )
    app = create_app(data_dir=tmp_path)
    client = TestClient(app, client=("127.0.0.1", 52000))
    call_order: list[tuple[str, str | None]] = []

    def fake_unbind(relay_origin, account_id, device_id, tunnel_secret="", site=None):
        call_order.append(("unbind", site))
        return {"ok": True}

    def fake_bind(**kwargs):
        call_order.append(("bind", kwargs["account"].get("site")))
        return {"ok": True, "channel": {"site": kwargs["account"].get("site")}}

    with (
        mock.patch("cosmicvllm.api.exchange_cosmicapi_oauth", return_value={
            "logged_in": True,
            "auth_method": "oauth",
            "site": "cn",
            "origin": "https://xn--api-o99fw79b.com",
            "account_id": "42",
            "username": "cn42",
            "display_name": "CN 42",
        }),
        mock.patch("cosmicvllm.api.unbind_cloud_compute_channel", side_effect=fake_unbind),
        mock.patch("cosmicvllm.api.bind_cloud_compute_channel", side_effect=fake_bind),
        mock.patch("cosmicvllm.tunnel.CosmicTunnelManager.start", return_value={"connected": True, "tunnel_id": "t1", "api_url": "https://xn--api-o99fw79b.com/vllm-tunnel/t1/v1"}),
    ):
        with mock.patch("cosmicvllm.api.start_cosmicapi_oauth", return_value={"state": "xyz", "expires_at": time.time() + 120}):
            assert client.post("/api/account/switch-site", json={"site": "cn"}).status_code == 200
        resp = client.get("/callback?code=abc&state=xyz")
        assert resp.status_code == 200

    assert call_order == [("unbind", "global"), ("bind", "cn")]


def test_auto_sync_retries_initial_bind_after_transient_error_and_respects_explicit_unbind(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({
            "cosmic_account": {
                "logged_in": True,
                "site": "cn",
                "account_id": "88",
                "username": "cn88",
                "channel_bound": False,
                "auto_bind_cloud": True,
            },
        }),
        encoding="utf-8",
    )
    app = create_app(data_dir=tmp_path)
    client = TestClient(app, client=("127.0.0.1", 50000))
    bind_calls: list[str] = []

    def fake_bind(**kwargs):
        bind_calls.append(kwargs["account"]["account_id"])
        return {"ok": True, "channel": {"site": "cn"}}

    with (
        mock.patch("cosmicvllm.tunnel.CosmicTunnelManager.start", return_value={"connected": True, "tunnel_id": "t2", "api_url": "https://xn--api-o99fw79b.com/vllm-tunnel/t2/v1"}),
        mock.patch("cosmicvllm.api.bind_cloud_compute_channel", side_effect=fake_bind),
    ):
        r = client.post("/api/tunnel/start")
        assert r.status_code == 200
    assert bind_calls == ["88"]

    # After explicit unbind-channel, auto_bind_cloud becomes False and tunnel start must NOT rebind automatically
    with mock.patch("cosmicvllm.api.unbind_cloud_compute_channel", return_value={"ok": True}) as m_unbind:
        ru = client.post("/api/account/unbind-channel")
        assert ru.status_code == 200
        assert m_unbind.call_args.kwargs.get("site") == "cn"

    bind_calls.clear()
    with (
        mock.patch("cosmicvllm.tunnel.CosmicTunnelManager.start", return_value={"connected": True, "tunnel_id": "t2", "api_url": "https://xn--api-o99fw79b.com/vllm-tunnel/t2/v1"}),
        mock.patch("cosmicvllm.api.bind_cloud_compute_channel", side_effect=fake_bind),
    ):
        r2 = client.post("/api/tunnel/start")
        assert r2.status_code == 200
    assert bind_calls == []


def test_detect_preferred_site_and_endpoint(tmp_path):
    _PREFERRED_SITE_CACHE["ts"] = 0.0

    def cn_only(req, timeout=4):
        if "xn--api-o99fw79b.com" in req.full_url:
            return _DummyHTTPResp({"success": True})
        raise RuntimeError("geo blocked")

    with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=cn_only):
        assert detect_preferred_site(force=True) == "cn"

    def global_only(req, timeout=4):
        if "cosmicapi.online" in req.full_url:
            return _DummyHTTPResp({"success": True})
        raise RuntimeError("cn timeout")

    with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=global_only):
        assert detect_preferred_site(force=True) == "global"

    # Both reachable (e.g. CN user on VPN): faster CN wins
    def both_cn_faster(req, timeout=4):
        if "cosmicapi.online" in req.full_url:
            time.sleep(0.05)
        return _DummyHTTPResp({"success": True})

    with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=both_cn_faster):
        assert detect_preferred_site(force=True) == "cn"

    # Verify /api/account/preferred-site endpoint is accessible before login
    app = create_app(data_dir=tmp_path)
    client = TestClient(app, client=("127.0.0.1", 50000))
    with mock.patch("cosmicvllm.api.detect_preferred_site", return_value="cn"):
        r = client.get("/api/account/preferred-site")
        assert r.status_code == 200
        assert r.json()["site"] == "cn"


def test_profile_avatar_401_auto_refresh_and_password_login_session_id():
    # 1. Password login deduplicates Set-Cookie headers & extracts session_id
    login_calls = {"n": 0}

    def fake_pwd_open(req, timeout=15):
        url = req.full_url
        if url.endswith("/api/status"):
            return _DummyHTTPResp({"data": {"service_terms_version": "cn-2026-11-10-v1"}})
        login_calls["n"] += 1
        if login_calls["n"] == 1:
            return _DummyHTTPResp(
                {"success": False, "code": "terms_acceptance_required", "terms_version": "cn-2026-12-01-v2"},
                set_cookies=["refresh_tok=old1; HttpOnly", "sid=s1; Path=/"],
            )
        return _DummyHTTPResp(
            {
                "success": True,
                "data": {
                    "access_token": "jwt-fresh",
                    "session": {"id": "sess-999"},
                    "user": {"id": 9, "username": "mark", "display_name": "Mark", "quota": 500000},
                },
            },
            set_cookies=["refresh_tok=new2; HttpOnly; Path=/"],
        )

    with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=fake_pwd_open):
        acc = login_cosmicapi_with_password("cn", "mark", "secret", terms_accepted=True)
    assert acc["session_id"] == "sess-999"
    assert "refresh_tok=new2" in acc["session_cookie"]
    assert "refresh_tok=old1" not in acc["session_cookie"]
    assert "sid=s1" in acc["session_cookie"]

    # 2. update_cosmic_display_name & upload_cosmic_avatar auto-refresh on 401
    def make_401_then_ok(target_path: str, ok_payload: dict):
        state = {"hits": 0}

        def handler(req, timeout=15):
            if req.full_url.endswith("/api/user/auth/refresh"):
                return _DummyHTTPResp(
                    {"success": True, "data": {"access_token": "jwt-refreshed", "session": {"id": "sess-new"}}},
                    set_cookies=["refresh_tok=rot3; HttpOnly"],
                )
            if req.full_url.endswith(target_path):
                state["hits"] += 1
                if state["hits"] == 1:
                    raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"{}"))
                assert req.headers.get("Authorization") == "Bearer jwt-refreshed"
                return _DummyHTTPResp(ok_payload)
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        return handler

    acc_name = {
        "site": "cn",
        "account_id": "9",
        "access_token": "jwt-expired",
        "session_cookie": "refresh_tok=new2",
        "session_id": "sess-999",
    }
    with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=make_401_then_ok("/api/user/self", {"success": True})):
        r_name = update_cosmic_display_name(acc_name, "Mark New")
    assert r_name["cloud_synced"] is True
    assert acc_name["access_token"] == "jwt-refreshed"
    assert acc_name["session_id"] == "sess-new"

    acc_av = {
        "site": "cn",
        "account_id": "9",
        "access_token": "jwt-expired",
        "session_cookie": "refresh_tok=new2",
        "session_id": "sess-999",
    }
    with mock.patch(
        "cosmicvllm.tunnel.open_url_resilient",
        side_effect=make_401_then_ok("/api/user/avatar", {"success": True, "data": {"avatar_url": "/uploads/a.png"}}),
    ):
        r_av = upload_cosmic_avatar(acc_av, b"\x89PNG\r\n\x1a\n", "image/png", "a.png")
    assert r_av["cloud_synced"] is True
    assert r_av["avatar_url"] == "https://xn--api-o99fw79b.com/uploads/a.png"
    assert acc_av["access_token"] == "jwt-refreshed"


def test_media_studio_modelscope_hf_mirror_and_git_clone_returncode(tmp_path):
    cfg = CosmicConfig(
        preferred_hub="modelscope",
        hf_mirror="https://custom-hf-mirror.local",
        cosmic_account={"site": "cn", "logged_in": True},
    )
    mgr = MediaStudioManager(data_dir=tmp_path, config_getter=lambda: cfg)

    # 1. Digital human git clone failure MUST NOT write .cosmic_ready, and tries GITHUB_MIRRORS fallback
    clone_urls: list[str] = []

    def fail_all_clones(cmd, **kwargs):
        if cmd[:2] == ["git", "clone"]:
            clone_urls.append(cmd[4])
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: unable to access")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    dh_meta = {
        "id": "cosmic-avatar-musetalk",
        "engine_id": "digital_human",
        "hf_repo": "TMElyralab/MuseTalk",
        "ms_repo": "TMElyralab/MuseTalk",
        "git_repo": "https://github.com/TMElyralab/MuseTalk.git",
    }
    mgr._download_states[dh_meta["id"]] = {"downloading": True, "progress": 3, "error": ""}
    with (
        mock.patch("cosmicvllm.media_studio.shutil.which", return_value="/usr/bin/git"),
        mock.patch("cosmicvllm.media_studio.subprocess.run", side_effect=fail_all_clones),
    ):
        mgr._download_model_worker(dh_meta, edition="windows")

    assert len(clone_urls) >= 3
    assert any("ghfast.top" in u for u in clone_urls)
    assert any("gh-proxy.com" in u for u in clone_urls)
    assert not (mgr._model_dir(dh_meta["id"]) / ".cosmic_ready").exists()
    assert mgr._download_states[dh_meta["id"]]["error"]

    # 2. ModelScope ms_repo is tried first; on ModelScope failure, falls back to configured store.config.hf_mirror FIRST
    img_meta = {
        "id": "cosmic-image-z-image-turbo",
        "engine_id": "image",
        "hf_repo": "Tongyi-MAI/Z-Image-Turbo",
        "ms_repo": "Tongyi-MAI/Z-Image-Turbo",
    }
    hf_endpoints_tried: list[str] = []
    ms_sdk_called = {"v": False}

    def fake_subproc(cmd, env=None, **kwargs):
        script = cmd[2] if len(cmd) > 2 else ""
        if "from modelscope." in script:
            ms_sdk_called["v"] = True
            return subprocess.CompletedProcess(cmd, 1, "", "ModuleNotFoundError: modelscope")
        if "from huggingface_hub " in script:
            ep = (env or {}).get("HF_ENDPOINT", "")
            hf_endpoints_tried.append(ep)
            if ep == "https://custom-hf-mirror.local":
                return subprocess.CompletedProcess(cmd, 0, "ok", "")
            return subprocess.CompletedProcess(cmd, 1, "", "err")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    mgr._download_states[img_meta["id"]] = {"downloading": True, "progress": 3, "error": ""}
    with (
        mock.patch("cosmicvllm.media_studio.subprocess.run", side_effect=fake_subproc),
        mock.patch("cosmicvllm.media_studio.open_url_resilient", side_effect=RuntimeError("ms api down")),
    ):
        mgr._download_model_worker(img_meta, edition="windows")

    assert ms_sdk_called["v"] is True
    assert hf_endpoints_tried == ["https://custom-hf-mirror.local"]
    assert (mgr._model_dir(img_meta["id"]) / ".cosmic_ready").is_file()

    # 3. Direct ModelScope HTTP API download succeeds when modelscope SDK is absent (writes weights & .cosmic_ready)
    speech_meta = {
        "id": "cosmic-speech-kokoro",
        "engine_id": "speech",
        "hf_repo": "hexgrad/Kokoro-82M",
        "ms_repo": "AI-ModelScope/Kokoro-82M",
    }

    def fake_ms_http(req, timeout=20):
        if "/repo/files" in req.full_url:
            return _DummyHTTPResp({
                "Data": {
                    "Files": [
                        {"Type": "blob", "Path": "README.md", "Size": 10},
                        {"Type": "blob", "Path": "weights/model.onnx", "Size": 12},
                    ]
                }
            })
        return _DummyHTTPResp(b"FAKEONNXDATA")

    mgr._download_states[speech_meta["id"]] = {"downloading": True, "progress": 3, "error": ""}
    with (
        mock.patch("cosmicvllm.media_studio.subprocess.run", return_value=subprocess.CompletedProcess(["py"], 1, "", "no sdk")),
        mock.patch("cosmicvllm.media_studio.open_url_resilient", side_effect=fake_ms_http),
    ):
        mgr._download_model_worker(speech_meta, edition="windows")

    ready_file = mgr._model_dir(speech_meta["id"]) / ".cosmic_ready"
    assert ready_file.is_file()
    ready_meta = json.loads(ready_file.read_text(encoding="utf-8"))
    assert ready_meta["source"] == "modelscope"
    assert ready_meta["repo_id"] == "AI-ModelScope/Kokoro-82M"
    assert (mgr._model_dir(speech_meta["id"]) / "weights" / "model.onnx").read_bytes() == b"FAKEONNXDATA"


def test_hub_hf_mirror_priority_github_resilient_and_cn_updater_order(tmp_path):
    # 1. _hf_candidate_bases respects user's configured hf_mirror FIRST
    bases = _hf_candidate_bases("https://my-custom-hf.example.com/")
    assert bases[0] == "https://my-custom-hf.example.com"

    # 2. list_github_files uses open_url_resilient (not raw urllib.request.urlopen)
    with mock.patch(
        "cosmicvllm.hub.open_url_resilient",
        return_value=_DummyHTTPResp([
            {
                "tag_name": "v1.0",
                "assets": [{"name": "demo-Q4_K_M.gguf", "size": 1024, "browser_download_url": "https://github.com/o/r/releases/download/v1.0/demo-Q4_K_M.gguf"}],
            }
        ]),
    ) as m_open:
        listed = list_github_files("o/r", {"total_vram_gib": 16.0, "ram": {"total_gib": 32.0}})
        assert m_open.called
        assert listed["total_files"] == 1

    # 3. Updater manifest puts xn--api-o99fw79b.com FIRST when site is CN, cosmicagi.online FIRST when Global
    (tmp_path / "config.json").write_text(
        json.dumps({"cosmic_account": {"logged_in": True, "site": "cn", "account_id": "1", "username": "u"}}),
        encoding="utf-8",
    )
    app_cn = create_app(data_dir=tmp_path)
    client_cn = TestClient(app_cn, client=("127.0.0.1", 50000))
    seen_cn: list[str] = []

    def fail_and_record(req, timeout=4.5):
        seen_cn.append(req.full_url)
        raise RuntimeError("offline")

    with mock.patch.dict("os.environ", {"COSMICVLLM_UPDATE_URL": ""}, clear=False):
        with mock.patch("cosmicvllm.api._open_update", side_effect=fail_and_record):
            r = client_cn.get("/api/app/update-check?edition=macos")
            assert r.status_code == 200
    assert seen_cn[0].startswith("https://xn--api-o99fw79b.com/")
