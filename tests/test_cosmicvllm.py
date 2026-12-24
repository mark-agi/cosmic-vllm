import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cosmicvllm
import cosmicvllm.config as cfg_mod
from cosmicvllm.api import create_app
from cosmicvllm.downloads import DownloadManager
from cosmicvllm.engines.adapters import detect_all_engines, resolve_launch_spec
from cosmicvllm.plugins import get_addons, get_doctor_report
from cosmicvllm.tunnel import import_to_local_cosmic_bot, login_cosmicapi_with_password


class CosmicVLLMV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp_unauth = tempfile.TemporaryDirectory()
        cls.unauth_app = create_app(data_dir=Path(cls._tmp_unauth.name))
        cls.unauth_client = TestClient(cls.unauth_app, client=("127.0.0.1", 50000))

        cls._tmp_auth = tempfile.TemporaryDirectory()
        # Seed an authenticated Cosmic account config for full workstation feature tests
        cfg_file = Path(cls._tmp_auth.name) / "config.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "cosmic_account": {
                        "logged_in": True,
                        "auth_method": "password",
                        "site": "global",
                        "account_id": "test-user",
                        "username": "test-user",
                        "display_name": "Test User",
                    }
                }
            ),
            encoding="utf-8",
        )
        cls.app = create_app(data_dir=Path(cls._tmp_auth.name))
        cls.client = TestClient(cls.app, client=("127.0.0.1", 50000))

    @classmethod
    def tearDownClass(cls):
        cls._tmp_unauth.cleanup()
        cls._tmp_auth.cleanup()

    def test_mandatory_cosmic_login_gate_blocks_unauthenticated_access(self):
        # Health & gate-info & HEAD / are accessible for rendering the login gate
        h = self.unauth_client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertFalse(h.json()["account_logged_in"])

        g = self.unauth_client.get("/api/account/gate-info")
        self.assertEqual(g.status_code, 200)
        self.assertFalse(g.json()["logged_in"])

        head_root = self.unauth_client.head("/")
        self.assertIn(head_root.status_code, (200, 404))  # 200 when dist/renderer built

        # Protected operational endpoints MUST reject unauthenticated requests with 401
        for path in ("/api/engines", "/api/library", "/api/plugins", "/api/hardware"):
            resp = self.unauth_client.get(path)
            self.assertEqual(resp.status_code, 401, f"{path} must require Cosmic login")
            self.assertEqual(resp.json()["detail"], "COSMIC_AUTH_REQUIRED")

        calc_unauth = self.unauth_client.post("/api/calculator/estimate", json={"gpu_model": "rtx_4090_48g"})
        self.assertEqual(calc_unauth.status_code, 401)

        # Tunnel status must mask api_key when not logged in
        tun = self.unauth_client.get("/api/tunnel/status")
        self.assertEqual(tun.status_code, 200)
        self.assertEqual(tun.json()["api_key"], "")

        # Bogus API key MUST be rejected (no bypass!)
        bad_tok = self.unauth_client.post(
            "/api/account/login-token",
            json={"site": "global", "username": "attacker", "api_token": "not-a-real-key"},
        )
        self.assertEqual(bad_tok.status_code, 400)

        # Unchecked terms MUST be rejected
        no_terms = self.unauth_client.post(
            "/api/account/login-password",
            json={"site": "global", "identifier": "test", "password": "wrong", "terms_accepted": False},
        )
        self.assertEqual(no_terms.status_code, 400)

    def test_remote_tunnel_locked_account_and_pin_unlock_flow(self):
        hdrs = {"x-cosmic-tunnel-prefix": "/vllm-tunnel/deadbeef01"}
        # Remote browser hitting a bound host without cookie MUST be blocked with REMOTE_UNLOCK_REQUIRED
        r_block = self.client.get("/api/engines", headers=hdrs)
        self.assertEqual(r_block.status_code, 401)
        self.assertEqual(r_block.json()["detail"], "REMOTE_UNLOCK_REQUIRED")

        # Remote gate does not disclose the user or local machine before unlock
        gi = self.client.get("/api/account/gate-info", headers=hdrs).json()
        self.assertTrue(gi["is_remote"])
        self.assertTrue(gi["logged_in"])
        self.assertFalse(gi["remote_unlocked"])
        self.assertIsNone(gi["bound_account"])
        self.assertNotIn("test-user", str(gi))
        self.assertEqual(gi["gpu_count"], 0)
        self.assertEqual(gi["hostname"], "CosmicVLLM")
        self.assertEqual(self.client.get("/api/account/status", headers=hdrs).json()["account"], {})

        # Remote browser CANNOT hijack/replace host account via login-password
        hijack = self.client.post(
            "/api/account/login-password",
            headers=hdrs,
            json={"site": "cn", "identifier": "other-user", "password": "secret", "terms_accepted": True},
        )
        self.assertEqual(hijack.status_code, 403)

        # Fetch host's auto-generated 6-digit PIN from local host
        pin_info = self.client.get("/api/account/dashboard-pin").json()
        pin = pin_info["pin"]
        self.assertTrue(pin.isdigit() and 4 <= len(pin) <= 6)

        # Wrong PIN is rejected
        bad = self.client.post("/api/account/remote-unlock", headers=hdrs, json={"method": "pin", "pin": "000000" if pin != "000000" else "999999"})
        self.assertEqual(bad.status_code, 400)

        # Correct PIN unlocks remote browser via HttpOnly cookie
        ok = self.client.post("/api/account/remote-unlock", headers=hdrs, json={"method": "pin", "pin": pin})
        self.assertEqual(ok.status_code, 200)
        cookie_val = ok.cookies.get("cvllm_remote_session")
        self.assertTrue(bool(cookie_val))

        # Subsequent remote request with cookie succeeds!
        r_ok = self.client.get("/api/engines", headers={**hdrs, "cookie": f"cvllm_remote_session={cookie_val}"})
        self.assertEqual(r_ok.status_code, 200)

        # Updating PIN on host immediately invalidates old remote cookie
        upd = self.client.post("/api/account/dashboard-pin", json={"pin": "246810"})
        self.assertEqual(upd.status_code, 200)
        r_revoked = self.client.get("/api/engines", headers={**hdrs, "cookie": f"cvllm_remote_session={cookie_val}"})
        self.assertEqual(r_revoked.status_code, 401)
        self.assertEqual(r_revoked.json()["detail"], "REMOTE_UNLOCK_REQUIRED")

    def test_health_version_and_hardware(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["ok"])
        self.assertTrue(body["account_logged_in"])
        self.assertEqual(body["version"], cosmicvllm.__version__)

        hw = self.client.get("/api/hardware").json()
        self.assertGreaterEqual(hw["ram"]["total_gib"], 8)
        self.assertIn("cpu_model", hw)
        self.assertTrue(bool(hw["cpu_model"]))

    def test_windows_vs_linux_editions_zero_leak(self):
        win = self.client.get("/api/engines?edition=windows").json()
        win_ids = {e["id"] for e in win["engines"]}
        # v2.4.0+: cosmic_universe & cosmic_hyper are shown transparently on Windows as Linux-exclusive
        self.assertEqual(win_ids, {"cosmic_turbo", "cosmic_compress", "cosmic_hyper", "cosmic_universe", "vllm", "standard"})
        win_uni = next(e for e in win["engines"] if e["id"] == "cosmic_universe")
        self.assertEqual(win_uni["group"], "tier")
        self.assertTrue(win_uni["available_on_edition"])
        self.assertFalse(win_uni["linux_exclusive"])
        win_hyp = next(e for e in win["engines"] if e["id"] == "cosmic_hyper")
        self.assertEqual(win_hyp["group"], "hardware_plugin")
        self.assertFalse(win_hyp["available"])
        self.assertTrue(win_hyp["linux_exclusive"])

        lin = self.client.get("/api/engines?edition=linux").json()
        lin_ids = {e["id"] for e in lin["engines"]}
        self.assertEqual(lin_ids, {"cosmic_turbo", "cosmic_compress", "cosmic_hyper", "cosmic_universe", "vllm", "standard"})
        lin_uni = next(e for e in lin["engines"] if e["id"] == "cosmic_universe")
        self.assertTrue(lin_uni["available_on_edition"])
        lin_hyp = next(e for e in lin["engines"] if e["id"] == "cosmic_hyper")
        self.assertTrue(lin_hyp["available_on_edition"])

        for payload in (win, lin):
            blob = json.dumps(payload, ensure_ascii=False).lower()
            self.assertNotIn("strata", blob)
            self.assertNotIn("freetoken", blob)
            self.assertNotIn("ktransformers", blob)
            self.assertNotIn("volta-forever", blob)
            self.assertNotIn("ninfer", blob)

    def test_plugins_addons_linux_exclusive_gpu_unlock_and_zero_leak(self):
        win_plg = self.client.get("/api/plugins?edition=windows").json()
        lin_plg = self.client.get("/api/plugins?edition=linux").json()

        win_addon_ids = {a["id"] for a in win_plg["addons"]}
        lin_addon_ids = {a["id"] for a in lin_plg["addons"]}
        # v2.4.0: gpu_unlock is displayed visibly on Windows tagged Linux-exclusive
        self.assertIn("gpu_unlock", win_addon_ids)
        self.assertIn("gpu_unlock", lin_addon_ids)
        win_gu = next(a for a in win_plg["addons"] if a["id"] == "gpu_unlock")
        self.assertFalse(win_gu["available_on_edition"])
        self.assertTrue(win_gu.get("linux_only"))
        self.assertFalse(win_plg["gpu_unlock"]["platform_supported"])
        self.assertTrue(lin_plg["gpu_unlock"]["platform_supported"])
        self.assertIn("pending_required_count", win_plg)
        self.assertIn("pending_required_count", lin_plg)

        for payload in (win_plg, lin_plg):
            blob = json.dumps(payload, ensure_ascii=False).lower()
            self.assertNotIn("strata", blob)
            self.assertNotIn("freetoken", blob)
            self.assertNotIn("ktransformers", blob)
            self.assertNotIn("3080 20g 实测", blob)

    def test_calculator_gpu_catalog_05b_to_3000b_and_concurrency(self):
        r = self.client.post(
            "/api/calculator/estimate",
            json={
                "gpu_model": "rtx_4090_48g",
                "gpu_count": 1,
                "ram_gb": 128,
                "pcie_gen": 4,
                "ram_type": "ddr5",
                "ram_channels": 4,
                "ssd_gb": 2000,
                "hdd_gb": 4000,
                "quant_level": "q4",
                "concurrency": 4,
                "context_k": 16,
                "linux_gpu_unlock": True,
                "edition": "linux",
            },
        ).json()

        profiles = r["catalog"]["gpus"]
        self.assertEqual(len(profiles), 60)
        self.assertEqual(len({g["id"] for g in profiles}), 60)
        added = {"apple_m1_8g": 8, "apple_m2_8g": 8, "apple_m2_16g": 16,
                 "apple_m3_8g": 8, "apple_m3_16g": 16, "apple_m4_32g": 32}
        self.assertEqual({g["id"]: g["vram_gib"] for g in profiles
                          if g["unified_memory"] and g["id"] in added}, added)
        self.assertEqual(len([g for g in profiles if g["id"] not in added]), 54)
        params = [m["params_b"] for m in r["models"]]
        self.assertEqual(len(params), 26)
        self.assertEqual(params[0], 0.5)
        self.assertEqual(params[-1], 3000.0)
        self.assertEqual(params, sorted(params))
        m35 = next(m for m in r["models"] if m["id"] == "m-35b-moe")
        self.assertGreaterEqual(m35["max_concurrency"], 4)
        self.assertGreater(m35["total_concurrent_tps"], m35["decode_tps"])
        self.assertNotIn("advice", r)
        blob = json.dumps(r, ensure_ascii=False).lower()
        self.assertNotIn("strata", blob)
        self.assertNotIn("freetoken", blob)
        self.assertNotIn("ktransformers", blob)

        r_3t = self.client.post(
            "/api/calculator/estimate",
            json={
                "gpu_model": "b200_192g",
                "gpu_count": 8,
                "ram_gb": 2048,
                "pcie_gen": 5,
                "ram_type": "ddr5",
                "ram_channels": 12,
                "ssd_gb": 8000,
                "hdd_gb": 0,
                "quant_level": "q4",
                "concurrency": 8,
                "context_k": 32,
                "linux_gpu_unlock": False,
                "edition": "linux",
            },
        ).json()
        self.assertEqual(r_3t["summary"]["max_deployable_b"], 3000.0)

    def test_tunnel_account_and_triple_hub(self):
        tun = self.client.get("/api/tunnel/status").json()
        self.assertIn("tunnel_id", tun)
        self.assertIn("dashboard_url", tun)

        acc = self.client.get("/api/account/status").json()
        self.assertTrue(acc["logged_in"])

        feat = self.client.get("/api/hub/featured").json()
        feat_blob = json.dumps(feat, ensure_ascii=False).lower()
        self.assertNotIn("3080 20g", feat_blob)
        self.assertNotIn("strata", feat_blob)
        self.assertNotIn("freetoken", feat_blob)
        self.assertNotIn("ktransformers", feat_blob)

        ms = self.client.get("/api/hub/search?source=modelscope&q=Qwen3&page_size=4")
        self.assertEqual(ms.status_code, 200)
        self.assertGreaterEqual(len(ms.json()["items"]), 1)

    def test_config_readonly_opt_fallback_and_lmstudio_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            (fake_home / ".lmstudio" / "models" / "repo").mkdir(parents=True)
            backends = fake_home / ".lmstudio" / "extensions" / "backends"
            exe_name = "llama-server.exe" if cfg_mod.IS_WINDOWS else "llama-server"
            for dname in [
                "llama.cpp-linux-x86_64-vulkan-avx2-2.56.0",
                "llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.71.0",
                "llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.83.0",
            ]:
                p = backends / dname
                p.mkdir(parents=True)
                (p / exe_name).write_text("bin", encoding="utf-8")

            # Cross-platform TurboQuant venv detection
            linux_venv = Path(tmp) / "linvenv"
            (linux_venv / "bin").mkdir(parents=True)
            lin_py = linux_venv / "bin" / "python3"
            lin_py.write_text("", encoding="utf-8")
            (linux_venv / "lib" / "python3.10" / "site-packages" / "multi_turboquant").mkdir(parents=True)
            self.assertTrue(cfg_mod.has_multi_turboquant(str(lin_py)))

            win_venv = Path(tmp) / "winvenv"
            (win_venv / "Scripts").mkdir(parents=True)
            win_py = win_venv / "Scripts" / "python.exe"
            win_py.write_text("", encoding="utf-8")
            (win_venv / "Lib" / "site-packages" / "multi_turboquant").mkdir(parents=True)
            self.assertTrue(cfg_mod.has_multi_turboquant(str(win_py)))

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("COSMICVLLM_DATA_DIR", None)
                with mock.patch.object(Path, "home", return_value=fake_home):
                    with mock.patch.object(cfg_mod, "__file__", "/opt/CosmicVLLM/resources/backend/cosmicvllm/config.py"):
                        self.assertEqual(cfg_mod.default_data_dir(), fake_home / ".cosmicvllm")
                    found_bins = cfg_mod.discover_lmstudio_llama_server()
                    self.assertTrue(found_bins)
                    self.assertIn("nvidia-cuda-avx2-2.83.0", found_bins[0])

                    # Upgrade migration: existing config without ~/.lmstudio/models picks it up automatically
                    cfg_dir = Path(tmp) / "appdata"
                    cfg_dir.mkdir()
                    (cfg_dir / "config.json").write_text(json.dumps({"model_dirs": [str(tmp)]}), encoding="utf-8")
                    store = cfg_mod.ConfigStore(data_dir=cfg_dir)
                    self.assertIn(str(fake_home / ".lmstudio" / "models"), store.config.model_dirs)

    def test_2fa_flow_token_does_not_raise_unbound_local_is_phone(self):
        class _DummyResp:
            status = 200
            headers = None
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self):
                return json.dumps({
                    "success": True,
                    "data": {"user": {"id": "u-1", "username": "mark", "display_name": "Mark"}},
                }).encode("utf-8")

        with mock.patch("cosmicvllm.tunnel.open_url_resilient", return_value=_DummyResp()):
            res = login_cosmicapi_with_password(
                site="cn",
                identifier="mark",
                password="",
                terms_accepted=True,
                totp_code="654321",
                flow_token="ft-2fa-test",
            )
        self.assertTrue(res["logged_in"])
        self.assertEqual(res["phone"], "")

    def test_linux_doctor_thresholds_and_addons_and_universe_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin_dir = Path(tmp) / "bin"
            fake_bin_dir.mkdir(parents=True)
            fake_llama = fake_bin_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")
            fake_llama.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
            cfg = cfg_mod.CosmicConfig(llamacpp_bin=str(fake_llama))
            hw = {
                "driver_version": "535.309.01",
                "cuda_version": "12.2",
                "gpus": [{
                    "name": "NVIDIA GeForce RTX 3080",
                    "vram_total_mib": 20480.0,
                    "pcie_gen": 3,
                    "pcie_width": 16,
                    "gpu_unlock_supported": True,
                    "gpu_unlock_family": "GA102",
                    "gpu_unlock_status": "Stable",
                    "pci_device_id": "0x220610DE",
                }],
                "ram": {"total_gib": 63.0, "available_gib": 58.0},
                "disks": [{"mount": "/", "free_gib": 45.0, "total_gib": 234.0}],
            }
            doc = get_doctor_report(cfg, hw, edition="linux")
            self.assertEqual(doc["overall"], "ok")

            with mock.patch("cosmicvllm.config.shutil.which", return_value=None):
                with mock.patch.object(cfg_mod, "detect_binary", side_effect=lambda k, p, c: str(fake_llama) if k == "COSMIC_LLAMACPP_BIN" else None):
                    addons = get_addons(cfg, hw, edition="linux")
                    fa = next(a for a in addons if a["id"] == "flash_attention")
                    self.assertTrue(fa["installed"])
                    self.assertTrue(fa.get("builtin_ready"))
                    self.assertEqual(fa["action_label"], "已安装 · 自动就绪")
                    tq = next(a for a in addons if a["id"] == "turboquant")
                    self.assertTrue(tq["installed"])
                    self.assertTrue(tq.get("builtin_ready"))
                    td = next(a for a in addons if a["id"] == "todesk_addon")
                    self.assertTrue(td["available_on_edition"])

                    engs = detect_all_engines(cfg, edition="linux")
                    for eid in ("cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"):
                        e = next(x for x in engs if x["id"] == eid)
                        self.assertEqual(e["available"], eid == "standard")
                        self.assertEqual(e["runtime_tier"], "native_builtin" if eid == "standard" else "not_installed")
                    vllm_eng = next(x for x in engs if x["id"] == "vllm")
                    self.assertFalse(vllm_eng["available"])
                    self.assertEqual(vllm_eng["runtime_tier"], "not_installed")

                # Without any binary at all, no fake 'bundled' status is claimed
                with mock.patch.object(cfg_mod, "detect_binary", return_value=None):
                    blank_cfg = cfg_mod.CosmicConfig()
                    blank_engs = detect_all_engines(blank_cfg, edition="linux")
                    for eid in ("cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"):
                        e = next(x for x in blank_engs if x["id"] == eid)
                        self.assertFalse(e["available"])
                        self.assertEqual(e["runtime_tier"], "not_installed")

            if os.name != "nt":
                with mock.patch("cosmicvllm.engines.adapters.platform.system", return_value="Linux"):
                    for eid in ("cosmic_turbo", "cosmic_compress", "cosmic_universe"):
                        with self.assertRaisesRegex(RuntimeError, "未就绪"):
                            resolve_launch_spec(model={"format":"gguf","path":"/tmp/demo.gguf"}, cfg=cfg, port=18089, engine_override=eid)
                    for eid in ("standard",):
                        spec = resolve_launch_spec(
                            model={"name": "Qwen3.6-27B-Q4_K_M", "path": "/tmp/demo.gguf", "format": "gguf", "is_moe": False, "size_gib": 15.4},
                            cfg=cfg,
                            port=18089,
                            engine_override=eid,
                        )
                        self.assertEqual(spec.engine_id, eid)
                        self.assertIn(str(fake_bin_dir), spec.env.get("LD_LIBRARY_PATH", ""))

    def test_sharded_gguf_delete_and_range_fallback_and_safe_502(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "models"
            mdir.mkdir()
            s1 = mdir / "Qwen3-Demo-00001-of-00002.gguf"
            s2 = mdir / "Qwen3-Demo-00002-of-00002.gguf"
            s1.write_bytes(b"a" * 32)
            s2.write_bytes(b"b" * 32)

            self.client.patch("/api/config", json={"model_dirs": [str(mdir)]})
            lib = self.client.get("/api/library").json()
            self.assertEqual(len(lib["models"]), 1)
            mid = lib["models"][0]["id"]
            self.assertEqual(lib["models"][0]["shards"], 2)

            del_res = self.client.delete(f"/api/library/{mid}")
            self.assertEqual(del_res.status_code, 200)
            self.assertFalse(s1.exists())
            self.assertFalse(s2.exists())

            # Test DownloadManager HEAD 405 -> Range 0-0 fallback + non-JSON upstream safe error
            payload = b"0123456789"
            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, *a): return
                def do_HEAD(self):
                    self.send_response(405)
                    self.end_headers()
                def do_GET(self):
                    if self.headers.get("Range") == "bytes=0-0":
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes 0-0/{len(payload)}")
                        self.send_header("Content-Length", "1")
                        self.end_headers()
                        self.wfile.write(payload[:1])
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                def do_POST(self):
                    cl = int(self.headers.get("Content-Length") or 0)
                    if cl > 0:
                        self.rfile.read(cl)
                    body = b"backend crashed plain text"
                    self.send_response(502)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            srv = HTTPServer(("127.0.0.1", 0), _Handler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base = f"http://127.0.0.1:{srv.server_address[1]}"
                dm = DownloadManager(Path(tmp))
                t = dm.start("github", "org/repo", "test.bin", f"{base}/test.bin", str(mdir))
                deadline = time.time() + 5.0
                status = ""
                while time.time() < deadline:
                    cur = next(x for x in dm.list_tasks() if x["id"] == t["id"])
                    status = cur["status"]
                    if status in ("completed", "failed"):
                        break
                    time.sleep(0.05)
                self.assertEqual(status, "completed")
                self.assertEqual((mdir / "repo" / "test.bin").read_bytes(), payload)

                # Safe non-JSON error handling on /v1/chat/completions when upstream returns plain text
                fake_st = {
                    "status": "ready",
                    "error": "",
                    "engine_id": "standard",
                    "engine_label": "普通模式",
                    "mode": "balanced",
                    "backend_url": base,
                    "supports_anthropic_native": False,
                    "model": {"name": "demo"},
                    "served_model_id": "demo",
                    "options": {},
                    "started_at": None,
                    "ready_at": time.time(),
                    "load_seconds": 1.0,
                }
                with mock.patch("cosmicvllm.supervisor.RuntimeSupervisor.status", return_value=fake_st):
                    chat_res = self.client.post(
                        "/v1/chat/completions",
                        json={"model": "demo", "messages": [{"role": "user", "content": "hi"}], "stream": False},
                    )
                self.assertEqual(chat_res.status_code, 502)
                self.assertIn("backend crashed plain text", chat_res.json()["error"]["message"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_calculator_fixed_file_download_does_not_substitute_larger_weights(self):
        weights = {"name": "model-Q4.gguf", "size_bytes": 20, "download_url": "https://example.invalid/file"}
        payload = {"repo_id": "fixture/model", "reference_bytes": 10}
        with mock.patch("cosmicvllm.api.list_modelscope_files", return_value={"files": [weights]}), \
                mock.patch.object(DownloadManager, "start", return_value={}) as start:
            result = self.client.post("/api/hub/quick-download", json=payload)
            self.assertEqual(result.status_code, 409)
            start.assert_not_called()
            payload["reference_bytes"] = 20
            self.assertEqual(self.client.post("/api/hub/quick-download", json=payload).status_code, 200)
            start.assert_called_once()

    def test_v21_calculator_physics_bare_gpu_finetune_gate_and_quick_download(self):
        # 1. V100 x2 235B MoE DDR4 vs DDR5 (>=40% speed jump)
        ddr4_res = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "v100_sxm2_32g", "gpu_count": 2, "ram_gb": 128,
            "pcie_gen": 3, "ram_type": "ddr4", "ram_channels": 4,
            "ssd_gb": 1000, "hdd_gb": 0, "quant_level": "q4",
            "concurrency": 3, "context_k": 16, "linux_gpu_unlock": False, "edition": "linux",
        }).json()
        ddr5_res = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "v100_sxm2_32g", "gpu_count": 2, "ram_gb": 128,
            "pcie_gen": 3, "ram_type": "ddr5", "ram_channels": 4,
            "ssd_gb": 1000, "hdd_gb": 0, "quant_level": "q4",
            "concurrency": 3, "context_k": 16, "linux_gpu_unlock": False, "edition": "linux",
        }).json()
        m235_4 = next(m for m in ddr4_res["models"] if m["id"] == "m-235b-moe")
        m235_5 = next(m for m in ddr5_res["models"] if m["id"] == "m-235b-moe")
        self.assertGreaterEqual(m235_5["decode_tps"], m235_4["decode_tps"] * 1.40)

        # 2. Context 8K vs 128K measurably changes max_concurrency & decode_tps
        ctx8 = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_3080_20g", "gpu_count": 1, "ram_gb": 63,
            "pcie_gen": 3, "ram_type": "ddr4", "ram_channels": 4,
            "quant_level": "q4", "concurrency": 1, "context_k": 8, "linux_gpu_unlock": False, "edition": "linux",
        }).json()
        ctx128 = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_3080_20g", "gpu_count": 1, "ram_gb": 63,
            "pcie_gen": 3, "ram_type": "ddr4", "ram_channels": 4,
            "quant_level": "q4", "concurrency": 1, "context_k": 128, "linux_gpu_unlock": False, "edition": "linux",
        }).json()
        m27_8 = next(m for m in ctx8["models"] if m["id"] == "m-27b")
        m27_128 = next(m for m in ctx128["models"] if m["id"] == "m-27b")
        self.assertGreater(m27_8["max_concurrency"], m27_128["max_concurrency"] * 4)
        self.assertGreater(m27_8["decode_tps"], m27_128["decode_tps"])

        # 3. 3080 20G + 63G DDR4 4ch on 125B MoE: Strata dynamic hot-expert cache (35-85 tok/s) vs static standard (5-22 tok/s)
        m125 = next(m for m in ctx8["models"] if m["id"] == "m-125b-moe")
        self.assertGreaterEqual(m125["decode_tps"], 35.0)
        self.assertLessEqual(m125["decode_tps"], 85.0)
        ctx8_std = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_3080_20g", "gpu_count": 1, "ram_gb": 63,
            "pcie_gen": 3, "ram_type": "ddr4", "ram_channels": 4,
            "quant_level": "q4", "concurrency": 1, "context_k": 8, "inference_mode": "standard", "edition": "linux",
        }).json()
        m125_std = next(m for m in ctx8_std["models"] if m["id"] == "m-125b-moe")
        self.assertGreaterEqual(m125_std["decode_tps"], 5.0)
        self.assertLessEqual(m125_std["decode_tps"], 22.0)

        ctx8_unlock = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_3080_20g", "gpu_count": 1, "ram_gb": 63,
            "pcie_gen": 3, "ram_type": "ddr4", "ram_channels": 4,
            "quant_level": "q4", "concurrency": 1, "context_k": 8, "linux_gpu_unlock": True, "edition": "linux",
        }).json()
        m27_u = next(m for m in ctx8_unlock["models"] if m["id"] == "m-27b")
        self.assertEqual(m27_u["prefill_tps"], m27_8["prefill_tps"])
        self.assertFalse(ctx8_unlock["inputs"]["linux_gpu_unlock"])
        self.assertEqual(self.client.post("/api/calculator/estimate", json={"gpu_model": "unknown"}).status_code, 422)

        # 4. Bare-metal lspci NVIDIA detection & check-driver & sudo prompt
        from cosmicvllm.hardware import detect_bare_nvidia_gpus
        from cosmicvllm.hub import infer_model_vendor, pick_recommended_file
        from cosmicvllm.plugins import check_nvidia_driver, install_addon
        lspci_sample = "03:00.0 VGA compatible controller [0300]: NVIDIA Corporation GA102 [GeForce RTX 3080] [10de:2206] (rev a1)\n"
        with mock.patch("os.name", "posix"), mock.patch("subprocess.check_output", return_value=lspci_sample):
            bare = detect_bare_nvidia_gpus()
            self.assertEqual(len(bare), 1)
            self.assertEqual(bare[0]["device_hex"], "2206")
            self.assertTrue(bare[0]["gpu_unlock_supported"])

        drv_chk = check_nvidia_driver({"gpus": [], "bare_gpus": bare, "driver_version": None}, edition="linux")
        self.assertFalse(drv_chk["driver_installed"])
        self.assertEqual(len(drv_chk["gpus"]), 1)

        with mock.patch("platform.system", return_value="Linux"), \
             mock.patch("cosmicvllm.plugins._can_sudo_nopasswd", return_value=False), \
             mock.patch("cosmicvllm.plugins._can_pkexec_local", return_value=False):
            need_pwd = install_addon("nvidia_driver", cfg_mod.CosmicConfig(), edition="linux", is_remote=True)
            self.assertTrue(need_pwd["needs_sudo_password"])

        # 5. Vendor inference, quick file selection & /finetune-ui/ remote gate
        self.assertEqual(infer_model_vendor("unsloth/Qwen3.6-27B-GGUF"), "qwen")
        self.assertEqual(infer_model_vendor("deepseek-ai/DeepSeek-R1"), "deepseek")
        picked = pick_recommended_file([
            {"name": "model-Q8_0.gguf", "path": "model-Q8_0.gguf", "size_bytes": 18 * 1024**3, "format": "gguf"},
            {"name": "model-Q4_K_M.gguf", "path": "model-Q4_K_M.gguf", "size_bytes": 10 * 1024**3, "format": "gguf"},
        ], {"total_vram_gib": 20.0, "ram": {"total_gib": 64.0}})
        self.assertEqual(picked[0]["name"], "model-Q4_K_M.gguf")

        ft_st = self.client.get("/api/finetune/status")
        self.assertEqual(ft_st.status_code, 200)
        self.assertEqual(ft_st.json()["url_path"], "/finetune-ui/")

        remote_block = self.client.get("/finetune-ui/", headers={"x-cosmic-tunnel-prefix": "/vllm-tunnel/deadbeef01"})
        self.assertEqual(remote_block.status_code, 401)

    def test_finetune_proxy_single_base_external_root_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            class _GradioMockHandler(BaseHTTPRequestHandler):
                def log_message(self, *a): return
                def do_GET(self):
                    if self.path == "/manifest.json":
                        self.send_response(404)
                        self.end_headers()
                        return
                    if self.path == "/config":
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({"root": "https://127.0.0.1:0", "version": "5.31.0"}).encode("utf-8"))
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    port = self.server.server_address[1]
                    html = (
                        f'<html><head><link rel="manifest" href="/manifest.json" />'
                        f'<script>window.gradio_config={{"root":"https://127.0.0.1:{port}"}};</script></head>'
                        f'<body><script src="./assets/app.js"></script></body></html>'
                    )
                    self.wfile.write(html.encode("utf-8"))

            srv = HTTPServer(("127.0.0.1", 0), _GradioMockHandler)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                mock_ft = {"installed": True, "installing": False, "running": True, "status": "running", "port": port, "url_path": "/finetune-ui/"}
                with mock.patch("cosmicvllm.finetune.LlamaFactoryManager.status", return_value=mock_ft):
                    res = self.client.get("/finetune-ui/", headers={"host": "127.0.0.1:1234"})
                    self.assertEqual(res.status_code, 200)
                    body = res.text
                    self.assertIn('<base href="/finetune-ui/" />', body)
                    self.assertNotIn("/finetune-ui/finetune-ui/", body)
                    self.assertIn('href="/finetune-ui/manifest.json"', body)
                    self.assertIn('"root":"http://127.0.0.1:1234/finetune-ui"', body)

                    mf = self.client.get("/finetune-ui/manifest.json")
                    self.assertEqual(mf.status_code, 200)
                    self.assertEqual(mf.json()["short_name"], "Cosmic 微调工坊")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_remote_account_endpoints_locked_and_pin_bruteforce_rate_limited(self):
        # Rate limiting belongs to a host, not to user-supplied forwarding headers.
        # Keep the intentional lockout isolated from other tests sharing cls.app.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "config.json").write_text(json.dumps({
            "cosmic_account": {"logged_in": True, "account_id": "limit-only"},
            "dashboard_pin": "453671",
        }))
        client = TestClient(create_app(data_dir=root), client=("127.0.0.1", 50301))
        self.addCleanup(client.close)
        hdrs = {
            "x-cosmic-tunnel-prefix": "/vllm-tunnel/deadbeef01",
            "x-forwarded-for": "203.0.113.77",
        }
        # Unauthenticated remote caller MUST NOT be able to logout, unbind, bind, or start OAuth
        for path, payload in (
            ("/api/account/logout", {}),
            ("/api/account/unbind-channel", {}),
            ("/api/account/bind-channel", {"channel_name": "evil"}),
            ("/api/account/oauth/start", {"site": "cn"}),
        ):
            r = client.post(path, headers=hdrs, json=payload)
            self.assertEqual(r.status_code, 401, f"{path} must block locked remote caller")
            self.assertEqual(r.json()["detail"], "REMOTE_UNLOCK_REQUIRED")

        # 5 wrong PIN attempts from same IP must trigger 429 lockout
        for i in range(4):
            r_bad = client.post("/api/account/remote-unlock", headers=hdrs, json={"method": "pin", "pin": "000001"})
            self.assertEqual(r_bad.status_code, 400, f"attempt {i + 1} expected 400")
        r_lock = client.post("/api/account/remote-unlock", headers=hdrs, json={"method": "pin", "pin": "000001"})
        self.assertEqual(r_lock.status_code, 429)
        r_still_locked = client.post("/api/account/remote-unlock", headers=hdrs, json={"method": "pin", "pin": "000001"})
        self.assertEqual(r_still_locked.status_code, 429)

    def test_import_to_local_cosmic_bot_writes_native_config_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            with mock.patch.object(Path, "home", return_value=fake_home):
                res = import_to_local_cosmic_bot(
                    base_url="http://127.0.0.1:1234/v1",
                    api_key="sk-cvllm-testkey123456",
                    models=["Qwen3.6-27B-Q4_K_M"],
                    active_model="Qwen3.6-27B-Q4_K_M",
                    tunnel_url="https://cosmicagi.online/vllm-tunnel/abc1234567/v1",
                    account={"site": "cn", "account_id": "tibomark", "username": "TiboMark"},
                )
            self.assertTrue(res["ok"])
            self.assertTrue(res["config_synced"])
            cfg_path = fake_home / ".cosmic-bots" / "config.json"
            self.assertTrue(cfg_path.is_file())
            cb_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            inst = cb_cfg["instances"]["openai-compat-cosmicvllm-local"]
            self.assertEqual(inst["driver"], "openai-compat")
            self.assertEqual(inst["access"], "api")
            self.assertEqual(inst["config"]["url"], "http://127.0.0.1:1234/v1")
            self.assertEqual(inst["config"]["key"], "sk-cvllm-testkey123456")
            self.assertIn("Qwen3.6-27B-Q4_K_M", inst["config"]["managedModels"])

    def test_strata_cli_launcher_and_dense_fallback(self):
        from cosmicvllm.config import CosmicConfig
        from cosmicvllm.engines.adapters import resolve_launch_spec

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctrl = root / "Strata" / "control"
            (ctrl / "python").mkdir(parents=True)
            (ctrl / "bin").mkdir(parents=True)
            py_name = "python.exe" if os.name == "nt" else "python3"
            fake_py = ctrl / "python" / py_name
            fake_py.write_text("", encoding="utf-8")
            fake_strata_py = ctrl / "strata.py"
            fake_strata_py.write_text("", encoding="utf-8")
            fake_llama = root / ("llama-server.exe" if os.name == "nt" else "llama-server")
            fake_llama.write_text("", encoding="utf-8")

            cfg = CosmicConfig(strata_bin=str(fake_strata_py), llamacpp_bin=str(fake_llama), strata_data_dir=str(root / "data"))
            with mock.patch("cosmicvllm.engines.adapters.platform.system", return_value="Windows"):
                # Flagship Flash-Next model uses bundled python + strata.py launch
                spec_moe = resolve_launch_spec(
                    model={"name": "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0", "path": str(root / "m" / "part1.gguf"), "format": "gguf", "shards": 2, "is_moe": True},
                    cfg=cfg,
                    port=18088,
                    engine_override="cosmic_compress",
                )
                self.assertEqual(spec_moe.internal_driver, "compress_core")
                self.assertEqual(spec_moe.command[0], str(fake_py))
                self.assertEqual(spec_moe.command[1], str(fake_strata_py))
                self.assertEqual(spec_moe.command[2], "launch")
                self.assertEqual(spec_moe.stop_command[:3], [str(fake_py), str(fake_strata_py), "launch"])
                self.assertEqual(spec_moe.env.get("PYTHONNOUSERSITE"), "1")

                dense = {"name": "gemma-4-E2B_q4_0-it", "path": str(root / "gemma.gguf"),
                         "format": "gguf", "shards": 1, "is_moe": False}
                with self.assertRaisesRegex(RuntimeError, "不支持"):
                    resolve_launch_spec(model=dense, cfg=cfg, port=18089, engine_override="cosmic_compress")
                spec_dense = resolve_launch_spec(model=dense, cfg=cfg, port=18089, engine_override="auto")
                self.assertEqual(spec_dense.engine_id, "standard")
                self.assertEqual(spec_dense.internal_driver, "native_cuda_core")
                self.assertEqual(spec_dense.command[0], str(fake_llama))

    def test_finetune_start_vram_guard(self):
        busy_runtime = {"status": "ready", "served_model_id": "Qwen3.8-27B-UD-Q4_K_M", "model": {"name": "Qwen3.8-27B-UD-Q4_K_M"}}
        with (
            mock.patch("cosmicvllm.supervisor.RuntimeSupervisor.status", return_value=busy_runtime),
            mock.patch("cosmicvllm.supervisor.RuntimeSupervisor.eject") as mock_eject,
            mock.patch("cosmicvllm.finetune.LlamaFactoryManager.start", return_value={"running": True, "status": "starting", "port": 7860}) as mock_start,
        ):
            # auto_eject_runtime=False rejects with 409 VRAM_OCCUPIED
            r409 = self.client.post("/api/finetune/start", json={"port": 7860, "auto_eject_runtime": False})
            self.assertEqual(r409.status_code, 409)
            self.assertIn("VRAM_OCCUPIED", r409.json()["detail"])
            mock_eject.assert_not_called()
            mock_start.assert_not_called()

            # auto_eject_runtime=True (default) auto-ejects inference runtime before starting LLaMA-Factory
            r200 = self.client.post("/api/finetune/start", json={"port": 7860})
            self.assertEqual(r200.status_code, 200)
            mock_eject.assert_called_once()
            mock_start.assert_called_once_with(port=7860)
            self.assertEqual(r200.json().get("ejected_runtime_model"), "Qwen3.8-27B-UD-Q4_K_M")

    def test_v24_profile_avatar_3tier_calc_and_retry(self):
        # 1. 3-tier context calculator with repo_id & native max_ctx_k
        r_max = self.client.post(
            "/api/calculator/estimate",
            json={
                "gpu_model": "rtx_5080_16g",
                "gpu_count": 1,
                "ram_gb": 24,
                "pcie_gen": 5,
                "ram_type": "ddr5",
                "ram_channels": 2,
                "ssd_gb": 1000,
                "hdd_gb": 0,
                "quant_level": "q4",
                "concurrency": 1,
                "context_tier": "max",
                "edition": "windows",
            },
        )
        self.assertEqual(r_max.status_code, 200)
        d = r_max.json()
        self.assertEqual(d["inputs"]["context_tier"], "max")
        m35 = next(m for m in d["models"] if m["id"] == "m-35b-moe")
        self.assertTrue(bool(m35.get("repo_id")))
        self.assertIn("context_tiers", m35)
        self.assertGreaterEqual(m35["context_tiers"]["max"]["ctx_k"], m35["context_tiers"]["mid"]["ctx_k"])
        self.assertGreater(
            m35["context_tiers"]["min"]["decode_tps"],
            m35["context_tiers"]["max"]["decode_tps"],
        )

        # 2. Profile view, nickname update, avatar upload + local serve
        with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=RuntimeError("offline")):
            prof = self.client.get("/api/account/profile")
            self.assertEqual(prof.status_code, 200)
            self.assertEqual(prof.json()["username"], "test-user")

            upd = self.client.put("/api/account/profile", json={"display_name": "Mark Pro"})
            self.assertEqual(upd.status_code, 200)
            self.assertEqual(upd.json()["display_name"], "Mark Pro")

            # Tiny valid 1x1 PNG data URL
            png_1x1 = (
                "data:image/png;base64,"
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
            )
            av = self.client.post("/api/account/avatar", json={"data_url": png_1x1, "filename": "mark.png"})
            self.assertEqual(av.status_code, 200)
            self.assertTrue(av.json()["ok"])

            av_get = self.client.get("/api/account/avatar/local")
            self.assertEqual(av_get.status_code, 200)
            self.assertEqual(av_get.headers["content-type"], "image/png")

        # 3. Hub avatar proxy rejects non-allowlisted host safely
        bad_av = self.client.get("/api/hub/avatar?url=https://evil.example.com/x.png")
        self.assertEqual(bad_av.status_code, 403)

    def test_v25_moe_auto_offload_progress_live_gateway_and_multi_keys(self):
        from cosmicvllm.config import CosmicConfig
        from cosmicvllm.engines.adapters import _build_native_llama_cmd, plan_auto_offload, resolve_launch_spec
        from cosmicvllm.library import scan_library
        from cosmicvllm.supervisor import parse_load_progress_line

        # 1. Smart MoE auto-offload on RTX 5080 16GB + 23.1GB RAM with 20.22 GiB Qwen3.6-35B-A3B
        model_35b = {
            "id": "m35b",
            "name": "Qwen3.6-35B-A3B-MXFP4_MOE",
            "path": "/tmp/Qwen3.6-35B-A3B-MXFP4_MOE.gguf",
            "format": "gguf",
            "size_gib": 20.22,
            "is_moe": True,
            "block_count": 40,
            "expert_count": 256,
            "is_hybrid_ssm": True,
            "kv_heads": 2,
        }
        plan = plan_auto_offload(
            model=model_35b,
            engine_id="cosmic_turbo",
            ctx=32768,
            kv_request="auto",
            total_vram_gib=15.92,
            free_vram_gib=14.6,
            free_ram_gib=12.0,
            total_ram_gib=23.12,
            cpu_threads=16,
        )
        self.assertEqual(plan["offload_mode"], "moe_tiered")
        self.assertGreaterEqual(plan["n_cpu_moe"], 10)
        self.assertLess(plan["n_cpu_moe"], 40)
        self.assertEqual(plan["n_gpu_layers"], 99)
        self.assertEqual(plan["parallel_slots"], 1)
        self.assertEqual(plan["kv_type"], "q4_0")
        self.assertLessEqual(plan["vram_est_gib"], 15.92)

        caps = {"--cache-type-k", "--cache-type-v", "-fa", "-ncmoe", "--n-cpu-moe", "--fit", "--fit-target", "--jinja", "--reasoning-format", "-np", "-b", "-ub", "-t", "--alias"}
        cmd, _env, opts = _build_native_llama_cmd(
            lc_bin="/fake/llama-server",
            model=model_35b,
            engine_id="cosmic_turbo",
            port=18090,
            ctx=32768,
            kv="auto",
            caps=caps,
            total_vram_gib=15.92,
            free_vram_gib=14.6,
            free_ram_gib=12.0,
            total_ram_gib=23.12,
            cpu_threads=16,
        )
        self.assertIn("-ncmoe", cmd)
        self.assertIn("-ctk", cmd)
        self.assertIn("q4_0", cmd)
        self.assertIn("-np", cmd)
        self.assertIn("--jinja", cmd)
        self.assertIn("--reasoning-format", cmd)
        self.assertNotIn("--fit", cmd)  # Must NEVER clash --fit on with explicit -ncmoe!
        self.assertTrue(bool(opts.get("plan_summary")))

        # 2. Power-user custom engine_config passthrough on standard mode
        cmd_std, _, _ = _build_native_llama_cmd(
            lc_bin="/fake/llama-server",
            model=model_35b,
            engine_id="standard",
            port=18091,
            ctx=16384,
            kv="q8_0",
            caps=caps,
            total_vram_gib=20.0,
            free_vram_gib=19.5,
            engine_config={"n_cpu_moe": 6, "ctx_size": 65536, "kv_cache_type": "q8_0", "parallel": 2, "extra_args": "--seed 42"},
        )
        self.assertIn("-ncmoe", cmd_std)
        self.assertEqual(cmd_std[cmd_std.index("-ncmoe") + 1], "6")
        self.assertEqual(cmd_std[cmd_std.index("-c") + 1], "65536")
        self.assertEqual(cmd_std[cmd_std.index("-np") + 1], "2")
        self.assertIn("--seed", cmd_std)

        # 3. Live load progress line parser
        p1, s1 = parse_load_progress_line("I srv load_model: loading model 'Qwen3.6-35B.gguf'")
        p2, _ = parse_load_progress_line("llm_load_tensors: offloaded 24/40 layers to GPU")
        p3, _ = parse_load_progress_line("I srv load_model: initializing, n_slots = 1, n_ctx_slot = 32768")
        p4, _ = parse_load_progress_line("I srv server_on_li: listening on http://127.0.0.1:18080")
        self.assertTrue(p1 < p2 < p3 < p4)
        self.assertTrue(bool(s1))

        # 4. Sidecar .cosmic_meta.json avatar persistence in scan_library
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "Qwen3.6-35B-A3B-GGUF"
            mdir.mkdir()
            (mdir / "Qwen3.6-35B-A3B-MXFP4_MOE.gguf").write_bytes(b"NOT_REAL_GGUF_BYTES")
            (mdir / ".cosmic_meta.json").write_text(
                json.dumps({"repo_id": "unsloth/Qwen3.6-35B-A3B-GGUF", "avatar_url": "https://modelscope.cn/api/v1/models/avatar.png"}),
                encoding="utf-8",
            )
            found = scan_library([tmp], {"total_vram_gib": 16.0, "ram": {"total_gib": 24.0}})
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["avatar_url"], "https://modelscope.cn/api/v1/models/avatar.png")
            self.assertEqual(found[0]["repo_id"], "unsloth/Qwen3.6-35B-A3B-GGUF")

        # 5. Multi-API-Key CRUD & Gateway Live Monitor + /props + /v1/models context window
        rk = self.client.get("/api/gateway/keys")
        self.assertEqual(rk.status_code, 200)
        created = self.client.post("/api/gateway/keys", json={"name": "Cosmic Bot 专用"})
        self.assertEqual(created.status_code, 200)
        sec_key = created.json()["key"]["key"]
        sec_id = created.json()["key"]["id"]
        self.assertTrue(sec_key.startswith("sk-cvllm-"))

        # Remote tunneled /props & /v1/models authenticate cleanly with secondary key!
        fake_ready = {
            "status": "ready",
            "engine_id": "cosmic_turbo",
            "served_model_id": "Qwen3.6-35B-A3B-MXFP4_MOE",
            "context_length": 65536,
            "options": {"parallel_slots": 1},
            "ready_at": 1796100000,
        }
        with mock.patch("cosmicvllm.supervisor.RuntimeSupervisor.status", return_value=fake_ready):
            r_props = self.client.get(
                "/props",
                headers={"x-cosmic-tunnel-prefix": "/vllm-tunnel/abc123", "Authorization": f"Bearer {sec_key}"},
            )
            self.assertEqual(r_props.status_code, 200)
            self.assertEqual(r_props.json()["default_generation_settings"]["n_ctx"], 65536)

            r_mod = self.client.get(
                "/v1/models",
                headers={"x-cosmic-tunnel-prefix": "/vllm-tunnel/abc123", "Authorization": f"Bearer {sec_key}"},
            )
            self.assertEqual(r_mod.status_code, 200)
            self.assertEqual(r_mod.json()["data"][0]["context_length"], 65536)

        rlive = self.client.get("/api/gateway/live")
        self.assertEqual(rlive.status_code, 200)
        self.assertIn("active_tasks", rlive.json())
        self.assertIn("stats", rlive.json())

        rdel = self.client.delete(f"/api/gateway/keys/{sec_id}")
        self.assertEqual(rdel.status_code, 200)
        self.assertEqual(len(rdel.json()["keys"]), 0)

    def test_v260_max_context_official_avatars_and_speed_matrix(self):
        from cosmicvllm.engines.adapters import _resolve_effective_ctx, estimate_mode_speeds
        from cosmicvllm.hub import get_featured_models, resolve_official_avatar

        # 1. Dynamic "拉满上下文" (context_length=0) supports 1M+ models without 256K cap
        eff_1m, is_max_1m = _resolve_effective_ctx({"max_context": 1_048_576}, 0)
        self.assertEqual(eff_1m, 1_048_576)
        self.assertTrue(is_max_1m)

        eff_256k, is_max_256k = _resolve_effective_ctx({"max_context": 262144}, 0)
        self.assertEqual(eff_256k, 262144)
        self.assertTrue(is_max_256k)

        # 2. Official avatars on all featured models + ModelScope typo auto-repair
        feat = get_featured_models({"total_vram_gib": 16.0, "ram": {"total_gib": 24.0}})
        self.assertTrue(all(f.get("avatar_url", "").startswith("https://resources.modelscope.cn/") for f in feat))
        repaired = resolve_official_avatar("unsloth/Qwen3.6", "qwen", "https://resouces.modelscope.cn/avatar/test.png")
        self.assertEqual(repaired, "https://resources.modelscope.cn/avatar/test.png")

        # 3. Hardware-aware per-mode speed estimation on RTX 5080 16GB vs 35B MoE
        hw_5080 = {
            "gpus": [{"name": "NVIDIA GeForce RTX 5080", "vram_total_mib": 16303.0, "vram_free_mib": 14600.0}],
            "total_vram_gib": 15.92,
            "ram": {"total_gib": 23.12, "available_gib": 16.0},
            "cpu_threads": 16,
        }
        model_35b = {
            "name": "Qwen3.6-35B-A3B-MXFP4_MOE",
            "size_gib": 20.22,
            "is_moe": True,
            "is_hybrid_ssm": True,
            "block_count": 40,
            "expert_count": 256,
            "expert_used_count": 8,
            "kv_heads": 2,
            "max_context": 262144,
        }
        est = estimate_mode_speeds(model_35b, hw_5080, context_length=65536)
        self.assertIn("cosmic_turbo", est)
        self.assertIn("standard", est)
        self.assertGreater(est["cosmic_turbo"]["estimated_tps_mid"], est["standard"]["estimated_tps_mid"])

        # 4. /api/hardware/speed-matrix endpoint works cleanly
        r_mat = self.client.get("/api/hardware/speed-matrix?context_length=32768")
        self.assertEqual(r_mat.status_code, 200)
        jm = r_mat.json()
        self.assertIn("modes", jm)
        self.assertIn("cosmic_turbo", jm["modes"])

    def test_v280_usage_roi_hf_redirect_calc_arch_mode_and_pcie(self):
        from cosmicvllm.usage import UsageLedger, infer_params_b

        # 1. Local token metering & API cost-savings ROI ledger
        with tempfile.TemporaryDirectory() as tmp:
            ledger = UsageLedger(Path(tmp) / "usage_ledger.json")
            self.assertEqual(infer_params_b("Qwen3.6-35B-A3B-MXFP4"), 35.0)
            self.assertEqual(infer_params_b("DeepSeek-R1-671B-Q4_K_M"), 671.0)
            ledger.record_inference(model_name="Qwen3.6-35B-A3B-MXFP4", prompt_tokens=1_000_000, completion_tokens=1_000_000)
            summary = ledger.get_summary({"gpus": [{"name": "NVIDIA GeForce RTX 5080"}], "ram": {"total_gib": 32.0}})
            self.assertEqual(summary["total_tokens"], 2_000_000)
            self.assertEqual(summary["total_requests"], 1)
            self.assertGreater(summary["estimated_saved_cny"], 0.0)
            self.assertEqual(summary["hardware_cost_cny"], 22000.0)

            ledger.set_hardware_cost_cny(18000.0)
            summary2 = ledger.get_summary()
            self.assertEqual(summary2["hardware_cost_cny"], 18000.0)
            self.assertTrue(summary2["hardware_cost_is_custom"])

        # 2. ROI settings endpoint & profile payload expose local_usage
        r_roi = self.client.put("/api/account/roi-settings", json={"hardware_cost_cny": 12000})
        self.assertEqual(r_roi.status_code, 200)
        self.assertEqual(r_roi.json()["hardware_cost_cny"], 12000.0)

        with mock.patch("cosmicvllm.tunnel.open_url_resilient", side_effect=RuntimeError("offline")):
            prof = self.client.get("/api/account/profile").json()
            self.assertIn("local_usage", prof)
            self.assertEqual(prof["local_usage"]["hardware_cost_cny"], 12000.0)

        # 3. Calculator Dense vs MoE filter, Inference Modes, PCIe 3 vs 5 delta & RTX 5080 full-VRAM calibration
        r_dense = self.client.post("/api/calculator/estimate", json={"gpu_model": "rtx_5080_16g", "arch_filter": "dense"}).json()
        r_moe = self.client.post("/api/calculator/estimate", json={"gpu_model": "rtx_5080_16g", "arch_filter": "moe"}).json()
        self.assertTrue(all(not m["is_moe"] for m in r_dense["models"]))
        self.assertTrue(all(m["is_moe"] for m in r_moe["models"]))
        self.assertGreaterEqual(len(r_dense["models"]), 10)
        self.assertGreaterEqual(len(r_moe["models"]), 12)

        r_p3 = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_5080_16g", "gpu_count": 1, "ram_gb": 64, "pcie_gen": 3, "ram_type": "ddr5", "ram_channels": 2, "context_tier": "mid",
        }).json()
        r_p5 = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_5080_16g", "gpu_count": 1, "ram_gb": 64, "pcie_gen": 5, "ram_type": "ddr5", "ram_channels": 2, "context_tier": "mid",
        }).json()
        m35_p3 = next(m for m in r_p3["models"] if m["id"] == "m-35b-moe")
        m35_p5 = next(m for m in r_p5["models"] if m["id"] == "m-35b-moe")
        self.assertGreater(m35_p5["decode_tps"], m35_p3["decode_tps"])
        self.assertLess(m35_p5["load_seconds"], m35_p3["load_seconds"])

        # RTX 5080 full-VRAM 8B Q4 realistic >130 tok/s
        m8_5080 = next(m for m in r_p5["models"] if m["id"] == "m-8b")
        self.assertGreater(m8_5080["decode_tps"], 115.0)
        self.assertLessEqual(m8_5080["decode_tps"], 140.0)

        # vLLM mode requires full VRAM (35B MoE > 16G -> insufficient, 8B 4-user concurrency > Turbo)
        r_vllm = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_5080_16g", "ram_gb": 64, "concurrency": 4, "context_tier": "mid", "inference_mode": "vllm",
        }).json()
        r_comp = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_5080_16g", "ram_gb": 64, "concurrency": 4, "context_tier": "mid", "inference_mode": "cosmic_compress",
        }).json()
        m35_vllm = next(m for m in r_vllm["models"] if m["id"] == "m-35b-moe")
        self.assertEqual(m35_vllm["status"], "insufficient")
        m8_vllm = next(m for m in r_vllm["models"] if m["id"] == "m-8b")
        m8_comp = next(m for m in r_comp["models"] if m["id"] == "m-8b")
        self.assertGreater(m8_comp["max_concurrency"], m8_vllm["max_concurrency"])
        self.assertGreater(m8_vllm["total_concurrent_tps"], m8_comp["total_concurrent_tps"])

    def test_v281_remote_api_key_mount_custom_b_calc_and_prefill_flags(self):
        from cosmicvllm.engines.adapters import _build_native_llama_cmd

        # 1. Remote tunnel requests with node API key can access runtime/library (Cosmic Bots remote mount!),
        #    while unauthenticated remote requests are blocked with 401 REMOTE_UNLOCK_REQUIRED,
        #    and account mutation endpoints remain strictly PIN-locked even with API key.
        api_key = self.client.get("/api/tunnel/status").json().get("api_key") or ""
        self.assertTrue(bool(api_key))
        tunnel_hdr = {"X-Cosmic-Tunnel-Prefix": "/vllm-tunnel/testnode"}
        r_no_key = self.client.get("/api/runtime/status", headers=tunnel_hdr)
        self.assertEqual(r_no_key.status_code, 401)
        self.assertEqual(r_no_key.json().get("detail"), "REMOTE_UNLOCK_REQUIRED")

        r_with_key = self.client.get(
            "/api/runtime/status",
            headers={**tunnel_hdr, "Authorization": f"Bearer {api_key}"},
        )
        self.assertEqual(r_with_key.status_code, 200)

        r_lib_key = self.client.get(
            "/api/library",
            headers={**tunnel_hdr, "X-API-Key": api_key},
        )
        self.assertEqual(r_lib_key.status_code, 200)

        r_dl_key = self.client.get(
            "/api/downloads",
            headers={**tunnel_hdr, "Authorization": f"Bearer {api_key}"},
        )
        self.assertEqual(r_dl_key.status_code, 401)

        # 2. Custom arbitrary-B simulator (5B runnable, 500B insufficient with shortfall & verdict)
        r_5b = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_5080_16g",
            "gpu_count": 1,
            "ram_gb": 64,
            "pcie_gen": 5,
            "ram_type": "ddr5",
            "ram_channels": 2,
            "context_tier": "mid",
            "custom_params_b": 5,
            "custom_is_moe": False,
        }).json()
        cm5 = r_5b["custom_model"]
        self.assertIsNotNone(cm5)
        self.assertEqual(cm5["params_b"], 5.0)
        self.assertEqual(cm5["status"], "ready")
        self.assertEqual(cm5["shortfall_gib"], 0.0)
        self.assertGreater(cm5["decode_tps"], 150.0)
        self.assertGreater(r_5b["summary"]["max_pool_b"], r_5b["summary"]["max_vram_only_b"])

        r_500b = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_5080_16g",
            "gpu_count": 1,
            "ram_gb": 64,
            "pcie_gen": 5,
            "ram_type": "ddr5",
            "ram_channels": 2,
            "context_tier": "mid",
            "custom_params_b": 500,
            "custom_is_moe": False,
        }).json()
        cm500 = r_500b["custom_model"]
        self.assertEqual(cm500["status"], "insufficient")
        self.assertGreater(cm500["shortfall_gib"], 100.0)
        self.assertIn("不足", cm500["verdict"])
        self.assertIn("500B", cm500["verdict"])

        # 3. Native llama-server cmd uses --load-mode none, -tb, and --cache-reuse 256 on CPU-offloaded MoE
        model_35b = {
            "path": "/tmp/fake-qwen35b.gguf",
            "name": "Qwen3.6-35B-A3B-MXFP4_MOE",
            "size_gib": 20.22,
            "is_moe": True,
            "is_hybrid_ssm": True,
            "block_count": 40,
            "expert_count": 256,
            "expert_used_count": 8,
            "kv_heads": 2,
            "max_context": 262144,
        }
        caps = {"-fa", "-ctk", "-ctv", "-ncmoe", "-lm", "-tb", "--cache-reuse", "-ub", "--jinja"}
        cmd, _env, _plan = _build_native_llama_cmd(
            lc_bin="/usr/bin/llama-server",
            model=model_35b,
            engine_id="cosmic_turbo",
            port=18181,
            ctx=65536,
            kv="auto",
            caps=caps,
            total_vram_gib=15.92,
            free_vram_gib=14.6,
            free_ram_gib=20.0,
            total_ram_gib=32.0,
            cpu_threads=16,
        )
        self.assertIn("--load-mode", cmd)
        self.assertEqual(cmd[cmd.index("--load-mode") + 1], "none")
        self.assertIn("-tb", cmd)
        self.assertIn("--cache-reuse", cmd)
        self.assertEqual(cmd[cmd.index("--cache-reuse") + 1], "256")

    def test_v290_macos_apple_silicon_mlx_engine_and_zero_leak(self):
        from cosmicvllm.config import CosmicConfig
        from cosmicvllm.engines.adapters import _build_apple_mlx_launch_spec, resolve_launch_spec
        from cosmicvllm.library import scan_library
        from cosmicvllm.usage import default_hardware_cost_cny

        # 1. macOS edition engines & plugins: 3 clean tiers + baseline llama.cpp + zero internal leak
        mac_eng = self.client.get("/api/engines?edition=macos").json()
        self.assertEqual(mac_eng["edition"], "macos")
        mac_ids = [e["id"] for e in mac_eng["engines"]]
        self.assertEqual(mac_ids, ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard", "vllm"])
        turbo = next(e for e in mac_eng["engines"] if e["id"] == "cosmic_turbo")
        self.assertIn("速度模式", turbo["name"])
        self.assertTrue(turbo["supports_anthropic"])

        mac_plg = self.client.get("/api/plugins?edition=macos").json()
        self.assertEqual(mac_plg["edition"], "macos")
        drv_chk = next(c for c in mac_plg["doctor"]["checks"] if c["id"] == "driver")
        self.assertEqual(drv_chk["status"], "ok")
        self.assertIn("Metal", drv_chk["value"])

        for payload in (mac_eng, mac_plg):
            blob = json.dumps(payload, ensure_ascii=False).lower()
            for forbidden in ("rapid-mlx", "vllm-mlx", "omlx", "mlx-lm", "llama-factory", "multi-turboquant", "strata", "freetoken", "ktransformers"):
                self.assertNotIn(forbidden, blob, f"Brand leak found: {forbidden}")

        # 2. Apple Silicon MLX directory discovery & launch spec flags
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "Qwen3-4B-4bit"
            mdir.mkdir()
            (mdir / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen3",
                    "num_hidden_layers": 36,
                    "num_key_value_heads": 8,
                    "max_position_embeddings": 40960,
                    "quantization": {"bits": 4, "group_size": 64},
                }),
                encoding="utf-8",
            )
            (mdir / "model.safetensors").write_bytes(b"x" * 1024)
            found = scan_library([tmp], {"is_apple_silicon": True, "total_vram_gib": 16.0, "ram": {"total_gib": 16.0}})
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["format"], "mlx")
            self.assertIn("苹果", found[0]["quant"])
            self.assertNotIn("MLX", found[0]["quant"])
            self.assertIn("cosmic_turbo", found[0]["compatible_engines"])

            spec = _build_apple_mlx_launch_spec(
                mlx_bin="/opt/cosmic/bin/rapid-mlx",
                model=found[0],
                engine_id="cosmic_turbo",
                port=18190,
                ctx=32768,
                kv="q4_0",
                mode="max_speed",
                use_spec=True,
                env=os.environ.copy(),
            )
            self.assertEqual(spec.internal_driver, "cosmic_apple_mlx")
            self.assertTrue(spec.supports_anthropic_native)
            self.assertIn("serve", spec.command)
            self.assertIn("--enable-prefix-cache", spec.command)
            self.assertIn("--force-spec-decode", spec.command)
            self.assertIn("--kv-cache-dtype", spec.command)

            # Verify resolve_launch_spec on macOS dispatches MLX folder to cosmic_apple_mlx
            fake_mlx = Path(tmp) / "rapid-mlx"
            fake_mlx.write_text("#!/bin/sh\n", encoding="utf-8")
            cfg_mac = CosmicConfig(cosmic_mlx_bin=str(fake_mlx))
            with mock.patch("cosmicvllm.engines.adapters.platform.system", return_value="Darwin"):
                dispatched = resolve_launch_spec(model=found[0], cfg=cfg_mac, port=18191, engine_override="cosmic_turbo")
                self.assertEqual(dispatched.internal_driver, "cosmic_apple_mlx")

        # 3. Apple Silicon Unified Memory calculator (physics-calibrated to real M4 120 GB/s hardware!)
        r_m4 = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "apple_m4_16g", "ram_gb": 16, "context_tier": "mid", "inference_mode": "cosmic_turbo", "edition": "macos",
        }).json()
        r_m4_std = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "apple_m4_16g", "ram_gb": 16, "context_tier": "mid", "inference_mode": "standard", "edition": "macos",
        }).json()
        self.assertLessEqual(r_m4["summary"]["unified_pool_gib"], 16.0)
        m15_turbo = next(m for m in r_m4["models"] if m["id"] == "m-1.5b")
        m15_std = next(m for m in r_m4_std["models"] if m["id"] == "m-1.5b")
        # Real base M4 (120 GB/s) 1.5B Q4 runs ~55-85 tok/s; must NEVER claim impossible 160+ tok/s!
        self.assertGreaterEqual(m15_turbo["decode_tps"], 55.0)
        self.assertLessEqual(m15_turbo["decode_tps"], 92.0)
        self.assertGreaterEqual(m15_std["decode_tps"], 42.0)
        self.assertLessEqual(m15_std["decode_tps"], 75.0)
        m8_turbo = next(m for m in r_m4["models"] if m["id"] == "m-8b")
        m8_std = next(m for m in r_m4_std["models"] if m["id"] == "m-8b")
        self.assertEqual(m8_turbo["status"], "ready")
        self.assertGreater(m8_turbo["decode_tps"], m8_std["decode_tps"] * 1.15)
        self.assertLessEqual(m8_turbo["decode_tps"], 26.0)
        calc_blob = json.dumps(r_m4, ensure_ascii=False).lower()
        self.assertIn("兼容模式", calc_blob)
        for internal_term in ("turboquant", "strata", "freetoken", "ktransformers", "rapid-mlx", "omlx"):
            self.assertNotIn(internal_term, calc_blob)

        # 3b. Verify low-expert MoE (e.g. 2/2 experts = 100% active) is NEVER capped at 22%!
        from cosmicvllm.engines.adapters import estimate_plan_speed, plan_auto_offload
        moe_2x6b = {
            "name": "Qwen3-MOE-2x6B-12B-mlx",
            "format": "mlx",
            "size_gib": 8.79,
            "is_moe": True,
            "block_count": 55,
            "expert_count": 2,
            "expert_used_count": 2,
            "kv_heads": 8,
            "mlx_bits": 6,
        }
        p_mac = plan_auto_offload(
            moe_2x6b, "cosmic_turbo", ctx=32768, total_vram_gib=12.0, free_vram_gib=10.0, is_apple_silicon=True
        )
        self.assertEqual(p_mac["offload_mode"], "full_gpu")
        sp_mac = estimate_plan_speed(moe_2x6b, p_mac, gpu_name="Apple M4 (8核 Metal GPU)", gpu_count=1, total_ram_gib=16.0)
        # 8.79 GiB (9.44 GB) at 100% active on 120 GB/s M4 physically runs ~7-11 tok/s, NEVER 20-30 tok/s!
        self.assertGreaterEqual(sp_mac["estimated_tps_mid"], 6.5)
        self.assertLessEqual(sp_mac["estimated_tps_mid"], 11.5)

        # 4. Apple Silicon default hardware cost for ROI tracker
        self.assertEqual(default_hardware_cost_cny({"is_apple_silicon": True, "gpus": [{"name": "Apple M4 (8核 Metal GPU)"}], "ram": {"total_gib": 16}}), 8500)
        self.assertEqual(default_hardware_cost_cny({"is_apple_silicon": True, "gpus": [{"name": "Apple M4 Max"}], "ram": {"total_gib": 128}}), 38000)
        self.assertEqual(default_hardware_cost_cny({"is_apple_silicon": True, "gpus": [{"name": "Apple M3 Ultra"}], "ram": {"total_gib": 512}}), 72000)

    def test_v291_apple_mlx_finetune_manager_and_zero_leak(self):
        from cosmicvllm.finetune import AppleMlxFinetuneManager, _ITER_TRAIN_RE, _ITER_VAL_RE, _scrub_ft_log

        # 1. Log sanitizer removes all upstream/third-party engine strings
        cleaned = _scrub_ft_log("Running python -m mlx_lm lora via rapid-mlx & LLaMA-Factory on mlx-lm")
        for forbidden in ("mlx_lm", "mlx-lm", "rapid-mlx", "llama-factory"):
            self.assertNotIn(forbidden, cleaned.lower())

        # 2. macOS status endpoint returns apple_mlx backend with zero leaks
        st = self.client.get("/api/finetune/status?edition=macos").json()
        self.assertEqual(st["backend"], "apple_mlx")
        self.assertIn("apple_job", st)
        blob = json.dumps(st, ensure_ascii=False).lower()
        for forbidden in ("rapid-mlx", "mlx-lm", "mlx_lm", "omlx", "llama-factory", "llama.cpp"):
            self.assertNotIn(forbidden, blob)

        # 3. Sample dataset creation writes valid JSONL files
        with tempfile.TemporaryDirectory() as tmp:
            mgr = AppleMlxFinetuneManager(data_dir=Path(tmp) / "apple-ft")
            ds = mgr.create_sample_dataset()
            self.assertTrue(ds["ok"])
            self.assertGreaterEqual(ds["train_samples"], 10)
            self.assertGreaterEqual(ds["valid_samples"], 2)
            self.assertTrue((Path(ds["data_dir"]) / "train.jsonl").is_file())
            self.assertTrue((Path(ds["data_dir"]) / "valid.jsonl").is_file())

            # 4. Loss regex captures both Train loss & Val loss accurately
            mt = _ITER_TRAIN_RE.search("Iter 10: Train loss 2.410, Learning Rate 1.000e-04, It/sec 1.85")
            mv = _ITER_VAL_RE.search("Iter 20: Val loss 1.980, Val took 0.42s")
            self.assertIsNotNone(mt)
            self.assertIsNotNone(mv)
            self.assertEqual(int(mt.group(1)), 10)
            self.assertAlmostEqual(float(mt.group(2)), 2.410, places=3)
            self.assertEqual(int(mv.group(1)), 20)
            self.assertAlmostEqual(float(mv.group(2)), 1.980, places=3)

        # 5. Unified memory guard on /api/finetune/apple/train
        busy_rt = {"status": "ready", "model": {"name": "Qwen3-4B-4bit"}}
        with (
            mock.patch("cosmicvllm.supervisor.RuntimeSupervisor.status", return_value=busy_rt),
            mock.patch("cosmicvllm.supervisor.RuntimeSupervisor.eject") as mock_eject,
            mock.patch("cosmicvllm.finetune.AppleMlxFinetuneManager.start_train", return_value={"backend": "apple_mlx", "running": True, "status": "running"}) as mock_train,
        ):
            r409 = self.client.post(
                "/api/finetune/apple/train",
                json={"model_path": "/tmp/m", "data_dir": "/tmp/d", "auto_eject_runtime": False},
            )
            self.assertEqual(r409.status_code, 409)
            self.assertIn("MEMORY_OCCUPIED", r409.json()["detail"])
            mock_eject.assert_not_called()

            r200 = self.client.post(
                "/api/finetune/apple/train",
                json={"model_path": "/tmp/m", "data_dir": "/tmp/d", "auto_eject_runtime": True},
            )
            self.assertEqual(r200.status_code, 200)
            mock_eject.assert_called_once()
            mock_train.assert_called_once()

        # 6. macOS plugins payload has NO gpu_unlock addon
        mac_plg = self.client.get("/api/plugins?edition=macos").json()
        addon_ids = [a["id"] for a in mac_plg.get("addons", [])]
        self.assertNotIn("gpu_unlock", addon_ids)

    def test_v300_multimodal_speech_video_digital_human_and_zero_leak(self):
        import base64
        from cosmicvllm.media_studio import scrub_media_log

        # 1. Zero-leak log scrubbing for all third-party multimodal engine names
        scrubbed = scrub_media_log("Starting mflux + mlx-audio + faster-whisper + MuseTalk + EchoMimicV2 + LatentSync + diffusers + ComfyUI + stable-diffusion.cpp")
        for forbidden in ("mflux", "mlx-audio", "faster-whisper", "musetalk", "echomimic", "latentsync", "diffusers", "comfyui", "stable-diffusion.cpp"):
            self.assertNotIn(forbidden, scrubbed.lower())

        # 2. /api/media/status returns ALL 4 engines (image, video, speech, digital_human) on Mac, Windows & Linux with ZERO fake built-in avatar & ZERO UI leaks
        for ed in ("macos", "windows", "linux"):
            ms = self.client.get(f"/api/media/status?edition={ed}").json()
            self.assertEqual([e["id"] for e in ms["engines"]], ["image", "video", "speech", "digital_human"])
            self.assertGreaterEqual(len(ms["models"]), 15)
            model_ids = [m["id"] for m in ms["models"]]
            self.assertIn("cosmic-image-flux2-klein-4b", model_ids)
            self.assertIn("cosmic-image-z-image-turbo", model_ids)
            self.assertIn("cosmic-image-qwen-image", model_ids)
            self.assertNotIn("cosmic-avatar-studio", model_ids, "Fake built-in slideshow avatar must NOT exist")
            ms_ui_blob = json.dumps(
                [{"name": e["name"], "sub": e["subtitle"]} for e in ms["engines"]]
                + [{"name": m["name"], "sum": m["summary"], "tags": m["tags"]} for m in ms["models"]],
                ensure_ascii=False,
            ).lower()
            for forbidden in ("mflux", "musetalk", "echomimic", "latentsync", "mlx-audio", "faster-whisper", "kokoro-onnx", "diffusers", "comfyui"):
                self.assertNotIn(forbidden, ms_ui_blob, f"Multimodal UI leak on {ed}: {forbidden}")

        api_key = self.client.get("/api/gateway/keys").json()["primary_key"]
        auth_hdr = {"Authorization": f"Bearer {api_key}"}

        # 3. Image Generation async job API (/v1/images/jobs, /v1/images, /v1/images/{id})
        rimg = self.client.post(
            "/v1/images/jobs",
            headers=auth_hdr,
            json={"model": "cosmic-image-flux2-klein-4b", "prompt": "minimalist warm studio", "size": "1024x1024", "steps": 4, "auto_eject_llm": False},
        )
        self.assertEqual(rimg.status_code, 200)
        img_id = rimg.json()["id"]
        self.assertEqual(rimg.json()["object"], "image")
        self.assertEqual(self.client.get(f"/v1/images/{img_id}", headers=auth_hdr).status_code, 200)
        self.assertTrue(any(x["id"] == img_id for x in self.client.get("/v1/images", headers=auth_hdr).json()["data"]))

        # 4. Voice Clone Library CRUD + /v1/audio/voices + /v1/audio/speech real WAV output
        fake_wav_b64 = base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32).decode("ascii")
        rv = self.client.post(
            "/api/media/voices",
            json={"name": "Mark 测试原声", "data_url": f"data:audio/wav;base64,{fake_wav_b64}", "filename": "mark.wav", "ref_text": "大家好"},
        )
        self.assertEqual(rv.status_code, 200)
        vid = rv.json()["voice"]["id"]
        vlist = self.client.get("/v1/audio/voices", headers=auth_hdr).json()
        self.assertTrue(any(v["id"] == vid for v in vlist["data"]))

        rs = self.client.post(
            "/v1/audio/speech",
            headers=auth_hdr,
            json={"model": "cosmic-speech-kokoro", "voice": "zh-female-warm", "input": "你好 Cosmic vLLM", "response_format": "wav"},
        )
        self.assertEqual(rs.status_code, 200)
        self.assertEqual(rs.headers["content-type"], "audio/wav")
        self.assertTrue(rs.content.startswith(b"RIFF"), "TTS must emit valid RIFF/WAVE bytes")
        self.assertGreater(len(rs.content), 1000)

        # 5. Avatar Library CRUD + /v1/digital-human/avatars
        png_1x1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        ra = self.client.post(
            "/api/media/avatars",
            json={"name": "白背心主播", "data_url": png_1x1, "filename": "host.png"},
        )
        self.assertEqual(ra.status_code, 200)
        aid = ra.json()["avatar"]["id"]
        alist = self.client.get("/v1/digital-human/avatars", headers=auth_hdr).json()
        self.assertTrue(any(a["id"] == aid for a in alist["data"]))
        aprev = self.client.get(f"/api/media/avatars/{aid}/preview")
        self.assertEqual(aprev.status_code, 200)

        # 6. Async Video API (/v1/videos & /v1/video/generations alias) + Neural Digital Human API
        rvid = self.client.post(
            "/v1/videos",
            headers=auth_hdr,
            json={"model": "cosmic-video-wan21-1.3b", "prompt": "cyberpunk neon rain", "size": "832x480", "seconds": 2, "auto_eject_llm": False},
        )
        self.assertEqual(rvid.status_code, 200)
        tid = rvid.json()["id"]
        self.assertEqual(rvid.json()["object"], "video")
        self.assertEqual(self.client.get(f"/v1/videos/{tid}", headers=auth_hdr).status_code, 200)
        self.assertEqual(self.client.get(f"/v1/video/generations/{tid}", headers=auth_hdr).status_code, 200)

        rdh = self.client.post(
            "/v1/digital-human/generations",
            headers=auth_hdr,
            json={"model": "cosmic-avatar-musetalk", "avatar_id": aid, "text": "测试神经口播视频", "aspect_ratio": "9:16", "auto_eject_llm": False},
        )
        self.assertEqual(rdh.status_code, 200)
        dh_id = rdh.json()["id"]
        self.assertEqual(self.client.get(f"/v1/digital-human/{dh_id}", headers=auth_hdr).status_code, 200)

        # 7. Remote tunnel auth enforces Bearer API key on ALL multimodal /v1/* endpoints
        tun_hdrs = {"x-cosmic-tunnel-prefix": "/vllm-tunnel/deadbeef02"}
        self.assertEqual(self.client.post("/v1/images/jobs", headers=tun_hdrs, json={"prompt": "blocked"}).status_code, 401)
        self.assertEqual(self.client.post("/v1/audio/speech", headers=tun_hdrs, json={"input": "blocked"}).status_code, 401)
        self.assertEqual(self.client.get("/v1/images", headers={**tun_hdrs, **auth_hdr}).status_code, 200)
        self.assertEqual(self.client.get("/v1/audio/voices", headers={**tun_hdrs, **auth_hdr}).status_code, 200)

        # 8. Cleanup voice & avatar
        self.assertEqual(self.client.delete(f"/api/media/voices/{vid}").status_code, 200)
        self.assertEqual(self.client.delete(f"/api/media/avatars/{aid}").status_code, 200)

    def test_v4_strata_full_model_coverage_and_freetoken_routing(self):
        from cosmicvllm.config import CosmicConfig
        from cosmicvllm.engines.adapters import _match_strata_model, resolve_launch_spec

        # The current CUDA 12 release supports specific GGUF architectures and quants.
        cases = [
            ({"name": "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0", "architecture": "qwen4exp"}, "qwen"),
            ({"name": "unsloth/Qwen3.8-Flash-Next-UD-Q4_K_XL"}, "unsloth"),
            ({"name": "Qwen3.8-Flash-Next-Coder-IQ1_M"}, "coder"),
            ({"name": "Swift-Qwen3.8-Flash-Next-IQ3_S"}, "swift"),
            ({"name": "Qwen3.6-35B-A3B-UD-Q6_K_XL", "architecture": "qwen35moe"}, "qwen36"),
        ]
        for name in ("Qwen3.8-27B-UD-Q4_K_XL", "Qwen3-Coder-480B-A35B-IQ2_XS",
                     "DeepSeek-R1-0528-Q4_K_M", "GLM-5-MoE-IQ3_S", "Custom-70B-Q4_K_M"):
            self.assertIsNone(_match_strata_model({"name": name, "is_moe": True, "size_gib": 62.0}))
        for mdl, expected_fam in cases:
            matched = _match_strata_model(mdl)
            self.assertIsNotNone(matched, f"Expected Strata match for {mdl['name']}")
            self.assertEqual(matched[0], expected_fam, f"Family mismatch for {mdl['name']}: {matched}")

        # Small dense edge model still safely falls back
        self.assertIsNone(_match_strata_model({"name": "gemma-4-E2B_q4_0-it", "path": "/m/gemma.gguf", "params": "2B", "is_moe": False, "size_gib": 1.6}))

        # Verify dedicated FreeToken launch spec includes --served-model-name, MoE hot cache & MTP
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ft = root / ("ft.exe" if os.name == "nt" else "ft")
            ft.write_text("", encoding="utf-8")
            cfg = CosmicConfig(freetoken_bin=str(ft))
            with mock.patch("cosmicvllm.engines.adapters.platform.system", return_value="Windows"):
                spec = resolve_launch_spec(
                    model={"name": "Qwen3.8-35B-A3B", "path": str(root / "q.gguf"), "format": "gguf", "is_moe": True, "has_mtp": True},
                    cfg=cfg,
                    port=18095,
                    engine_override="cosmic_turbo",
                    speculative=True,
                )
                self.assertEqual(spec.internal_driver, "turbo_core")
                self.assertIn("--served-model-name", spec.command)
                self.assertIn("--moe-cache-auto", spec.command)
                self.assertIn("--spec-algo", spec.command)
                self.assertIn("mtp", spec.command)

    def test_v4_vllm_and_fallback_free_speedups(self):
        from cosmicvllm.config import CosmicConfig
        from cosmicvllm.engines.adapters import _build_native_llama_cmd, resolve_launch_spec

        # 1. Fallback native core automatically enables --moe-cache-mib, --spec-type draft-mtp & --k-cache-hadamard when supported
        caps = {
            "--cache-type-k", "--cache-type-v", "-fa", "-ncmoe", "--n-cpu-moe",
            "--moe-cache-mib", "--moe-cache-cpu-share", "--spec-type", "--k-cache-hadamard",
            "-np", "-b", "-ub", "-t", "--alias", "--jinja",
        }
        mdl_moe = {
            "id": "m-moe-mtp",
            "name": "Qwen3.8-125B-MoE",
            "path": "/tmp/q125b.gguf",
            "format": "gguf",
            "size_gib": 60.0,
            "is_moe": True,
            "has_mtp": True,
            "block_count": 64,
            "expert_count": 128,
        }
        cmd, _, _ = _build_native_llama_cmd(
            lc_bin="/fake/llama-server",
            model=mdl_moe,
            engine_id="cosmic_turbo",
            port=18096,
            ctx=32768,
            kv="q4_0",
            caps=caps,
            total_vram_gib=24.0,
            free_vram_gib=22.0,
            free_ram_gib=96.0,
            total_ram_gib=128.0,
            cpu_threads=16,
            use_spec=True,
        )
        self.assertIn("--moe-cache-mib", cmd)
        self.assertIn("--moe-cache-cpu-share", cmd)
        self.assertIn("--spec-type", cmd)
        self.assertIn("draft-mtp", cmd)
        self.assertIn("--k-cache-hadamard", cmd)

        # 2. vLLM unlocks CUDA Graph (no --enforce-eager by default), prefix caching, chunked prefill & suffix decoding
        with tempfile.TemporaryDirectory() as tmp:
            fake_py = Path(tmp) / ("python.exe" if os.name == "nt" else "python3")
            fake_py.write_text("", encoding="utf-8")
            cfg = CosmicConfig(vllm_python=str(fake_py))
            mock_caps = {"--enable-prefix-caching", "--enable-chunked-prefill", "--speculative-config", "spec_suffix"}
            with (
                mock.patch("cosmicvllm.engines.adapters.platform.system", return_value="Linux"),
                mock.patch("cosmicvllm.engines.adapters.probe_vllm_caps", return_value=mock_caps),
            ):
                spec = resolve_launch_spec(
                    model={"name": "Qwen3-32B", "path": tmp, "format": "safetensors"},
                    cfg=cfg,
                    port=18097,
                    engine_override="vllm",
                    speculative=True,
                )
                self.assertNotIn("--enforce-eager", spec.command)
                self.assertIn("--enable-prefix-caching", spec.command)
                self.assertIn("--enable-chunked-prefill", spec.command)
                self.assertIn("--speculative-config", spec.command)
                self.assertIn('{"method": "suffix"}', spec.command)

    def test_v4_strict_whitelabel_privacy_across_all_editions_and_scrubbers(self):
        from cosmicvllm.media_studio import scrub_media_log
        from cosmicvllm.runtimes import _scrub_runtime_log

        forbidden = (
            "strata", "freetoken", "ktransformers", "llama-server",
            "flashattention", "pagedattention", "radix", "numa", "rapid-mlx", "vllm-mlx",
            "omlx", "mlx-lm", "nunchaku", "svdquant", "sageattention", "teacache",
            "para-attn", "dflash", "llama-factory", "llamafactory", "diffusers", "comfyui",
        )
        for ed in ("windows", "linux", "macos"):
            eng_blob = json.dumps(self.client.get(f"/api/engines?edition={ed}").json(), ensure_ascii=False).lower()
            plg_blob = json.dumps(self.client.get(f"/api/plugins?edition={ed}").json(), ensure_ascii=False).lower()
            for term in forbidden:
                self.assertNotIn(term, eng_blob, f"Leaked '{term}' in /api/engines?edition={ed}")
                self.assertNotIn(term, plg_blob, f"Leaked '{term}' in /api/plugins?edition={ed}")

        dirty_rt = "pip install freetoken nunchaku sageattention https://github.com/Niko1221/Strata llama.cpp FlashAttention"
        clean_rt = _scrub_runtime_log(dirty_rt).lower()
        for t in ("freetoken", "nunchaku", "sageattention", "strata", "llama.cpp", "flashattention", "github.com"):
            self.assertNotIn(t, clean_rt)

        dirty_media = "Loaded diffusers + nunchaku SVDQuant + sageattention + para-attn + TeaCache"
        clean_media = scrub_media_log(dirty_media).lower()
        for t in ("diffusers", "nunchaku", "svdquant", "sageattention", "para-attn", "teacache"):
            self.assertNotIn(t, clean_media)

    def test_v4_p0_desktop_prefs_update_check_file_extract_and_multimodal_tokens(self):
        import base64
        import io
        import zipfile
        from cosmicvllm import __version__
        from cosmicvllm.api import _estimate_messages_prompt_tokens, _parse_semver

        # 1. Current version and semver comparison
        self.assertEqual(__version__, "4.2.0")
        self.assertGreater(_parse_semver("4.1.1"), _parse_semver("4.1.0"))
        self.assertEqual(_parse_semver("v4.0.0"), (4, 0, 0))

        # 2. Desktop tray / auto-start / auto-restore config defaults & PATCH persistence
        cfg0 = self.client.get("/api/config").json()
        self.assertIs(cfg0.get("close_to_tray"), True)
        self.assertIs(cfg0.get("auto_start"), False)
        self.assertIs(cfg0.get("auto_restore_last_model"), True)
        cfg1 = self.client.patch(
            "/api/config",
            json={"close_to_tray": False, "auto_start": True, "auto_restore_last_model": False},
        ).json()
        self.assertIs(cfg1.get("close_to_tray"), False)
        self.assertIs(cfg1.get("auto_start"), True)
        self.assertIs(cfg1.get("auto_restore_last_model"), False)

        # 3. Chat file extraction: plain text, real .docx ZIP/XML, and minimal .pdf
        txt_b64 = base64.b64encode("def hello():\n    return 'Cosmic vLLM'\n".encode("utf-8")).decode("ascii")
        r_txt = self.client.post("/api/chat/extract-file", json={"filename": "demo.py", "content_base64": txt_b64})
        self.assertEqual(r_txt.status_code, 200)
        self.assertEqual(r_txt.json()["kind"], "text")
        self.assertIn("Cosmic vLLM", r_txt.json()["text"])

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(
                "word/document.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>Cosmic 第一段报告</w:t></w:r></w:p>"
                "<w:p><w:r><w:t>算力回本进度 86%</w:t></w:r></w:p></w:body></w:document>",
            )
        docx_b64 = "data:application/vnd.openxmlformats-officedocument.wordprocessingml.document;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        r_docx = self.client.post("/api/chat/extract-file", json={"filename": "report.docx", "content_base64": docx_b64})
        self.assertEqual(r_docx.status_code, 200)
        self.assertEqual(r_docx.json()["kind"], "docx")
        self.assertIn("Cosmic 第一段报告", r_docx.json()["text"])
        self.assertIn("算力回本进度 86%", r_docx.json()["text"])

        mini_pdf = b"%PDF-1.4\n1 0 obj\n<< /Length 44 >>\nstream\nBT /F1 12 Tf (Hello Cosmic PDF) Tj ET\nendstream\nendobj\n%%EOF"
        r_pdf = self.client.post(
            "/api/chat/extract-file",
            json={"filename": "spec.pdf", "content_base64": base64.b64encode(mini_pdf).decode("ascii")},
        )
        self.assertEqual(r_pdf.status_code, 200)
        self.assertEqual(r_pdf.json()["kind"], "pdf")
        self.assertIn("Hello Cosmic PDF", r_pdf.json()["text"])

        # 4. Multimodal token estimator ignores base64 image bloat
        huge_img = "data:image/png;base64," + ("A" * 200_000)
        est = _estimate_messages_prompt_tokens([
            {"role": "user", "content": [{"type": "text", "text": "看看这张图"}, {"type": "image_url", "image_url": {"url": huge_img}}]}
        ])
        self.assertLess(est, 1500)
        self.assertGreaterEqual(est, 512)

        # 5. In-app update check compares semver and selects edition asset cleanly
        fake_manifest = json.dumps({
            "version": "4.9.0",
            "published_at": "2026-12-16",
            "release_notes": "- 优化系统托盘与开机自启\n- 支持更多多模态模型",
            "assets": {
                "macos": {"url": "https://cosmicagi.cn/downloads/CosmicVLLM-4.9.0-arm64.dmg", "filename": "CosmicVLLM-4.9.0-arm64.dmg", "sha256": "a" * 64},
                "windows": {"url": "https://cosmicagi.cn/downloads/CosmicVLLM-4.9.0-Setup.exe", "filename": "CosmicVLLM-4.9.0-Setup.exe", "sha256": "b" * 64},
            },
        }).encode("utf-8")

        class _FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self, _n=-1):
                return fake_manifest

        with mock.patch("cosmicvllm.api._open_update", return_value=_FakeResp()):
            r_upd = self.client.get("/api/app/update-check?edition=macos")
            self.assertEqual(r_upd.status_code, 200)
            uj = r_upd.json()
            self.assertTrue(uj["has_update"])
            self.assertEqual(uj["latest_version"], "4.9.0")
            self.assertTrue(uj["download_url"].endswith(".dmg"))
            self.assertEqual(uj["sha256"], "a" * 64)

    def test_v41_finetune_2_swift_rl_apple_rl_dataset_upload_and_zero_leak(self):
        import base64
        from cosmicvllm.finetune import AppleMlxFinetuneManager, CosmicSwiftFinetuneManager, _scrub_ft_log

        # 1. Win/Linux status exposes all 16 training & RL paradigms with ZERO upstream framework name leaks
        st_win = self.client.get("/api/finetune/status?edition=windows").json()
        p_ids = {p["id"] for p in st_win.get("paradigms") or []}
        for required in ("sft", "pt", "vlm", "grpo", "dapo", "gspo", "rloo", "reinforce_plus_plus", "ppo", "chord", "dpo", "orpo", "simpo", "kto", "cpo", "rm"):
            self.assertIn(required, p_ids)
        blob_win = json.dumps(st_win, ensure_ascii=False).lower()
        for banned in ("ms-swift", "llama-factory", "llamafactory", "deepspeed", "unsloth", "bitsandbytes", "gradio"):
            self.assertNotIn(banned, blob_win)

        # 2. macOS status exposes all 7 Apple Silicon SFT / VLM / RL paradigms with ZERO leaks
        st_mac = self.client.get("/api/finetune/status?edition=macos").json()
        mac_ids = {p["id"] for p in st_mac.get("paradigms") or []}
        for required in ("sft", "vlm", "grpo", "gspo", "dpo", "orpo", "cpo"):
            self.assertIn(required, mac_ids)
        blob_mac = json.dumps(st_mac, ensure_ascii=False).lower()
        for banned in ("mlx-lm", "mlx-vlm", "rapid-mlx", "vllm-mlx", "ms-swift"):
            self.assertNotIn(banned, blob_mac)

        # 3. Hardware-aware anti-OOM preset works on all 3 editions
        for ed in ("windows", "linux", "macos"):
            pr = self.client.get(f"/api/finetune/preset?edition={ed}&paradigm=grpo&model_size_gib=18")
            self.assertEqual(pr.status_code, 200)
            self.assertTrue(pr.json().get("grad_checkpoint"))

        # 4. CSV upload auto-converts Chinese columns into DPO & GRPO JSONL datasets
        csv_dpo = "问题,回答,差回答\n什么是GRPO?,群体相对策略优化，低显存训推理链。,不知道。\nMac能微调吗?,支持Apple统一内存本地LoRA与GRPO。,不能。\n"
        r_dpo = self.client.post(
            "/api/finetune/upload-dataset",
            json={"filename": "dpo.csv", "content_base64": base64.b64encode(csv_dpo.encode("utf-8")).decode("ascii"), "paradigm": "dpo", "edition": "windows"},
        )
        self.assertEqual(r_dpo.status_code, 200)
        self.assertEqual(r_dpo.json()["train_samples"], 2)
        self.assertTrue(Path(r_dpo.json()["train_file"]).is_file())

        r_samp = self.client.post("/api/finetune/sample-dataset", json={"paradigm": "grpo", "edition": "linux"})
        self.assertEqual(r_samp.status_code, 200)
        self.assertGreaterEqual(r_samp.json()["train_samples"], 6)

        # 5. ms-swift CLI command assembly for GRPO + custom Python reward plugin + QLoRA4 + multi-GPU
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CosmicSwiftFinetuneManager(data_dir=Path(tmp))
            cmd, env = mgr.build_train_command(
                paradigm="grpo",
                model_path="Qwen/Qwen3-8B",
                dataset_path=r_samp.json()["data_dir"],
                output_dir=str(Path(tmp) / "out"),
                train_type="qlora4",
                gpu_ids="0,1",
                reward_funcs=["format", "cosmic_json"],
                custom_reward_code="def custom_reward(completions, **kwargs):\n    return [1.0 for _ in completions]\n",
                num_generations=6,
                beta=0.05,
            )
            self.assertIn("swift.cli.rlhf", cmd)
            self.assertIn("--rlhf_type", cmd)
            self.assertIn("grpo", cmd)
            self.assertIn("--external_plugins", cmd)
            self.assertIn("cosmic_json", cmd)
            self.assertIn("cosmic_custom", cmd)
            self.assertIn("--quant_bits", cmd)
            self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0,1")

            # 6. Apple Silicon command assembly for GRPO, DPO & VLM
            amgr = AppleMlxFinetuneManager(data_dir=Path(tmp) / "mac")
            cmd_grpo = amgr.build_apple_command(paradigm="grpo", model_path="/m/qwen", data_dir="/d", adapter_dir="/a", num_generations=4)
            self.assertIn("mlx_lm_lora.train", cmd_grpo)
            self.assertIn("grpo", cmd_grpo)
            self.assertIn("--group-size", cmd_grpo)
            cmd_dpo = amgr.build_apple_command(paradigm="dpo", model_path="/m/qwen", data_dir="/d", adapter_dir="/a")
            self.assertIn("dpo", cmd_dpo)
            cmd_vlm = amgr.build_apple_command(paradigm="vlm", model_path="/m/qwen-vl", data_dir="/d", adapter_dir="/a")
            self.assertIn("mlx_vlm.lora", cmd_vlm)

        # 7. Scrubber strips all new training framework identifiers
        dirty = "Running ms-swift swift rlhf with deepspeed, unsloth, bitsandbytes, mlx-lm-lora, mlx-vlm, gradio"
        clean = _scrub_ft_log(dirty).lower()
        for t in ("ms-swift", "deepspeed", "unsloth", "bitsandbytes", "mlx-lm-lora", "mlx-vlm", "gradio"):
            self.assertNotIn(t, clean)

    def test_v41_multi_model_concurrent_pool_routing_and_slot_lifecycle(self):
        from cosmicvllm.config import CosmicConfig
        from cosmicvllm.engines.adapters import EngineLaunchSpec
        from cosmicvllm.supervisor import ModelSlot, RuntimeSupervisor

        sup = RuntimeSupervisor(lambda: CosmicConfig())
        s1 = ModelSlot(
            slot_id="slot-qwen",
            spec=EngineLaunchSpec(engine_id="cosmic_turbo", internal_driver="turbo_core", command=["echo"], env={}, port=18081),
            model={"id": "m-qwen", "name": "Qwen3-32B-Q4", "size_gib": 19.0},
            mode="max_speed",
            gpu_ids="0",
        )
        s1.status = "ready"
        s1.served_model_id = "Qwen3-32B-Q4"
        s1.ready_at = time.time()

        s2 = ModelSlot(
            slot_id="slot-ds",
            spec=EngineLaunchSpec(engine_id="cosmic_compress", internal_driver="compress_core", command=["echo"], env={}, port=18082),
            model={"id": "m-ds", "name": "DeepSeek-R1-32B", "size_gib": 20.0},
            mode="balanced",
            gpu_ids="1",
        )
        s2.status = "ready"
        s2.served_model_id = "DeepSeek-R1-32B"
        s2.ready_at = time.time()

        sup._slots = {"slot-qwen": s1, "slot-ds": s2}
        sup._primary_slot_id = "slot-qwen"

        st = sup.status()
        self.assertEqual(st["active_count"], 2)
        self.assertEqual(st["ready_count"], 2)
        self.assertEqual(len(st["slots"]), 2)
        self.assertEqual(st["served_model_id"], "Qwen3-32B-Q4")

        # Smart model-name routing directs each request to its exact concurrent port
        r_ds = sup.resolve_slot("DeepSeek-R1-32B")
        self.assertIsNotNone(r_ds)
        self.assertEqual(r_ds["port"], 18082)
        r_qw = sup.resolve_slot("Qwen3-32B-Q4")
        self.assertEqual(r_qw["port"], 18081)
        # Unknown model gracefully falls back to primary
        r_fb = sup.resolve_slot("any-default")
        self.assertEqual(r_fb["slot_id"], "slot-qwen")

        # Set primary switches default zero-downtime
        st2 = sup.set_primary("slot-ds")
        self.assertEqual(st2["slot_id"], "slot-ds")
        self.assertEqual(st2["served_model_id"], "DeepSeek-R1-32B")

        # Ejecting a single slot preserves the remaining concurrent model!
        st3 = sup.eject("slot-ds")
        self.assertEqual(st3["active_count"], 1)
        self.assertEqual(st3["slot_id"], "slot-qwen")
        self.assertEqual(st3["status"], "ready")

    def test_v42_hub_sort_size_format_vendor_filters_and_param_parsing(self):
        from cosmicvllm.hub import (
            _build_upstream_query,
            _matches_hub_filters,
            _sanitize_public_tags,
            classify_size_tier,
            format_params_label,
            parse_params_b,
            pick_recommended_file,
        )

        # 0. pick_recommended_file skips mtp-/mmproj/imatrix sidecar files in favor of the actual main GGUF
        sidecar_pick = pick_recommended_file(
            [
                {"name": "mtp-Qwen4-35B-A3B-Q8_0.gguf", "path": "mtp-Qwen4-35B-A3B-Q8_0.gguf", "format": "gguf", "size_bytes": 800_000_000},
                {"name": "Qwen4-35B-A3B-Q4_K_M.gguf", "path": "Qwen4-35B-A3B-Q4_K_M.gguf", "format": "gguf", "size_bytes": 19_000_000_000},
            ],
            {"total_vram_gib": 12.0, "ram": {"total_gib": 32.0}},
        )
        self.assertEqual(len(sidecar_pick), 1)
        self.assertEqual(sidecar_pick[0]["name"], "Qwen4-35B-A3B-Q4_K_M.gguf")

        # 1. Accurate parameter extraction across dense, MoE, NxMB, and trillion models
        self.assertEqual(parse_params_b("unsloth/Qwen4-35B-A3B-GGUF"), 35.0)
        self.assertEqual(classify_size_tier(35.0), "medium")
        self.assertEqual(format_params_label(35.0), "35B")

        self.assertEqual(parse_params_b("Qwen/Qwen3-1.7B-MLX-4bit"), 1.7)
        self.assertEqual(classify_size_tier(1.7), "tiny")
        self.assertEqual(format_params_label(1.7), "1.7B")

        self.assertEqual(parse_params_b("unsloth/DeepSeek-R1-671B-GGUF"), 671.0)
        self.assertEqual(classify_size_tier(671.0), "xlarge")
        self.assertEqual(parse_params_b("mistralai/Mixtral-8x7B-Instruct-v0.1"), 56.0)
        self.assertEqual(classify_size_tier(56.0), "large")
        self.assertEqual(parse_params_b("google/gemma-4-E2B-it-GGUF"), 2.0)

        # 2. Strict white-label tag sanitization
        clean_tags = _sanitize_public_tags(["qwen", "mlx", "mlx-lm", "llama.cpp", "moe", "region:cn"])
        self.assertEqual(clean_tags, ["qwen", "moe"])

        # 3. Upstream query composition + multi-facet filter matching
        self.assertEqual(_build_upstream_query("", format_filter="apple", vendor="qwen"), "Qwen MLX")
        self.assertEqual(_build_upstream_query("", format_filter="gguf", vendor="deepseek"), "DeepSeek GGUF")
        sample = {"params_b": 8.0, "is_gguf": True, "is_apple_native": False, "is_moe": False, "vendor": "qwen"}
        self.assertTrue(_matches_hub_filters(sample, size_tier="small", format_filter="gguf", vendor="qwen"))
        self.assertFalse(_matches_hub_filters(sample, size_tier="tiny", format_filter="gguf", vendor="qwen"))
        self.assertFalse(_matches_hub_filters(sample, size_tier="small", format_filter="apple", vendor="qwen"))

        # 4. API endpoint forwards sort / size_tier / format_filter / vendor cleanly
        captured: dict[str, Any] = {}

        def _fake_ms(q="", page=1, page_size=24, hw=None, sort="default", size_tier="all", format_filter="all", vendor="all"):
            captured.update(q=q, page=page, page_size=page_size, sort=sort, size_tier=size_tier, format_filter=format_filter, vendor=vendor)
            return {
                "source": "modelscope",
                "query": q,
                "page": page,
                "total": 1200,
                "has_more": True,
                "items": [{
                    "repo_id": "Qwen/Qwen3-4B-MLX-4bit",
                    "owner": "Qwen",
                    "name": "Qwen3-4B-MLX-4bit",
                    "vendor": "qwen",
                    "avatar_url": "",
                    "org_name": "Qwen",
                    "chinese_name": "",
                    "description": "Qwen3 4B",
                    "downloads": 50000,
                    "stars": 320,
                    "license": "Apache-2.0",
                    "tags": ["qwen"],
                    "updated_at": 1796675000,
                    "source": "modelscope",
                    "is_moe": False,
                    "is_gguf": False,
                    "is_apple_native": True,
                    "params_b": 4.0,
                    "params_label": "4B",
                    "size_tier": "tiny",
                    "web_url": "https://modelscope.cn/models/Qwen/Qwen3-4B-MLX-4bit",
                }],
            }

        with mock.patch("cosmicvllm.api.search_modelscope", side_effect=_fake_ms):
            r = self.client.get(
                "/api/hub/search?source=modelscope&q=&sort=newest&size_tier=tiny&format_filter=apple&vendor=qwen&page=2&page_size=24"
            )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(body["total"], 1200)
            self.assertTrue(body["has_more"])
            self.assertEqual(captured["sort"], "newest")
            self.assertEqual(captured["size_tier"], "tiny")
            self.assertEqual(captured["format_filter"], "apple")
            self.assertEqual(captured["vendor"], "qwen")
            self.assertEqual(captured["page"], 2)

    def test_v43_volta_existing_runtime_on_v100_and_cosmic_hyper_ninfer(self):
        import tempfile
        from cosmicvllm.calculator import estimate_hardware_performance
        from cosmicvllm.config import CosmicConfig
        from cosmicvllm.engines.adapters import detect_all_engines, resolve_launch_spec
        from cosmicvllm.hardware import detect_hyper_core_target, detect_volta_gpu
        from cosmicvllm.library import scan_library
        from cosmicvllm.plugins import get_all_plugins, get_volta_revive_status
        from cosmicvllm.runtimes import _scrub_runtime_log

        # 1. Hardware detection for Tesla V100 vs RTX 5090 vs RTX 3080
        self.assertTrue(detect_volta_gpu("Tesla V100-SXM2-32GB", "1DB5"))
        self.assertEqual(detect_hyper_core_target("Tesla V100-SXM2-32GB", "1DB5"), "v100")
        self.assertFalse(detect_volta_gpu("NVIDIA GeForce RTX 3080", "2206"))
        self.assertEqual(detect_hyper_core_target("NVIDIA GeForce RTX 5090", ""), "rtx5090")
        self.assertIsNone(detect_hyper_core_target("NVIDIA GeForce RTX 3080", "2206"))

        # 2. V100 on Linux with old driver (<580) flags the driver only. New optional installs are paused.
        cfg = CosmicConfig()
        hw_v100_old = {
            "os": "Linux",
            "driver_version": "550.90.07",
            "has_volta_gpu": True,
            "volta_driver_ok": False,
            "gpus": [{"name": "Tesla V100-SXM2-32GB", "device_hex": "1DB5", "driver_version": "550.90.07", "vram_total_mib": 32768, "vram_free_mib": 32000, "pcie_gen": 3, "pcie_width": 16, "volta_revive_supported": True}],
            "ram": {"total_gib": 128.0, "available_gib": 110.0},
        }
        vr_old = get_volta_revive_status(hw_v100_old, cfg=cfg, edition="linux")
        self.assertTrue(vr_old["hardware_supported"])
        self.assertFalse(vr_old["required"])
        self.assertFalse(vr_old["can_install"])
        self.assertTrue(vr_old["needs_driver_upgrade"])
        self.assertFalse(vr_old["active"])

        pl_old = get_all_plugins(cfg, hw_v100_old, edition="linux")
        pending_ids = [x["id"] for x in pl_old["pending_required_items"]]
        self.assertNotIn("volta_revive", pending_ids)

        # Non-V100 card on Linux must NOT flag volta_revive as required
        hw_3080 = {
            "os": "Linux",
            "driver_version": "580.196.07",
            "has_volta_gpu": False,
            "gpus": [{"name": "NVIDIA GeForce RTX 3080", "device_hex": "2206", "driver_version": "580.196.07", "vram_total_mib": 20480, "vram_free_mib": 19500, "pcie_gen": 4, "pcie_width": 16}],
            "ram": {"total_gib": 64.0, "available_gib": 50.0},
        }
        pl_3080 = get_all_plugins(cfg, hw_3080, edition="linux")
        self.assertNotIn("volta_revive", [x["id"] for x in pl_3080["pending_required_items"]])

        # 3. With vf binary + R580 driver, Linux V100 auto-wraps FreeToken & llama.cpp with vf + VF_TRITON_TC=1
        with tempfile.TemporaryDirectory() as td:
            vf_fake = Path(td) / "vf"
            ft_fake = Path(td) / "ft"
            hyper_fake = Path(td) / "ninfer-serve"
            gguf_fake = Path(td) / "Qwen3.5-35B-A3B-Q4_K_M.gguf"
            ninfer_fake = Path(td) / "qwen3_8_27b_nvfp4.ninfer"
            for p in (vf_fake, ft_fake, hyper_fake, gguf_fake, ninfer_fake):
                p.write_bytes(b"0" * 1024)
            cfg.volta_vf_bin = str(vf_fake)
            cfg.freetoken_bin = str(ft_fake)
            cfg.cosmic_hyper_bin = str(hyper_fake)

            hw_v100_ok = dict(hw_v100_old)
            hw_v100_ok["driver_version"] = "580.178.04"
            hw_v100_ok["volta_driver_ok"] = True
            vr_ok = get_volta_revive_status(hw_v100_ok, cfg=cfg, edition="linux")
            self.assertTrue(vr_ok["active"])

            with mock.patch.dict(os.environ, {"COSMICVLLM_EDITION": "linux"}):
                spec_v100 = resolve_launch_spec(
                    model={
                        "id": "m1", "name": "Qwen3.5-35B-A3B-Q4_K_M", "path": str(gguf_fake),
                        "format": "gguf", "is_moe": True, "size_gib": 21.0,
                        "host_gpu_name": "Tesla V100-SXM2-32GB", "host_has_volta_gpu": True,
                    },
                    cfg=cfg, port=18080, engine_override="cosmic_turbo",
                )
                self.assertEqual(spec_v100.command[0], str(vf_fake))
                self.assertEqual(spec_v100.env.get("VF_TRITON_TC"), "1")
                self.assertTrue(spec_v100.resolved_options.get("volta_revive_active"))

                # Non-V100 host must NOT wrap with vf
                spec_3080 = resolve_launch_spec(
                    model={
                        "id": "m2", "name": "Qwen3.5-35B-A3B-Q4_K_M", "path": str(gguf_fake),
                        "format": "gguf", "is_moe": True, "size_gib": 21.0,
                        "host_gpu_name": "NVIDIA GeForce RTX 3080", "host_has_volta_gpu": False,
                    },
                    cfg=cfg, port=18081, engine_override="cosmic_turbo",
                )
                self.assertEqual(spec_3080.command[0], str(ft_fake))

                # 4. .ninfer library scanning + Cosmic Hyper Core launch spec + white-label display_path
                scanned = scan_library([td], hw_v100_ok, [])
                nf_item = next((m for m in scanned if m["format"] == "ninfer"), None)
                self.assertIsNotNone(nf_item)
                self.assertEqual(nf_item["quant"], "NVFP4")
                self.assertEqual(nf_item["compatible_engines"], ["cosmic_hyper"])
                self.assertNotIn("ninfer", nf_item["display_path"].lower())

                spec_hyper = resolve_launch_spec(
                    model=nf_item, cfg=cfg, port=18082, engine_override="cosmic_hyper",
                )
                self.assertEqual(spec_hyper.engine_id, "cosmic_hyper")
                self.assertEqual(spec_hyper.command[0], str(hyper_fake))
                self.assertTrue(spec_hyper.supports_anthropic_native)
                self.assertIn("--spec", spec_hyper.command)

                # Linux engines list includes cosmic_hyper; macOS exposes 3 tiers + 2 baselines (no cosmic_hyper)
                lin_engs = [e["id"] for e in detect_all_engines(cfg, edition="linux")]
                self.assertIn("cosmic_hyper", lin_engs)
                mac_engs = [e["id"] for e in detect_all_engines(cfg, edition="macos")]
                self.assertEqual(mac_engs, ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard", "vllm"])

        # 5. White-label log scrubber strips volta-forever / nbald / ninfer / geoffwatts / Neroued
        scrubbed = _scrub_runtime_log("Installing nbald/volta-forever and geoffwatts/ninfer-v100 from Neroued/ninfer")
        for forbidden in ("volta-forever", "nbald", "ninfer", "geoffwatts", "neroued"):
            self.assertNotIn(forbidden, scrubbed.lower())

        # 6. Calculator V100 SXM2 32G with cosmic_hyper hits 100+ tok/s on 27B & 35B MoE
        calc_hyper = estimate_hardware_performance(
            gpu_model="v100_sxm2_32g", ram_gb=128, quant_level="q4",
            context_tier="mid", inference_mode="cosmic_hyper", edition="linux",
        )
        m27 = next(m for m in calc_hyper["models"] if m["id"] == "m-27b")
        m35 = next(m for m in calc_hyper["models"] if m["id"] == "m-35b-moe")
        self.assertGreater(m27["decode_tps"], 65.0)
        self.assertGreater(m35["decode_tps"], 115.0)

    def test_v44_volta_runtime_tuning_and_utf8_vllm_spawn_fix(self):
        import tempfile
        from cosmicvllm.config import CosmicConfig
        from cosmicvllm.engines.adapters import resolve_launch_spec

        with tempfile.TemporaryDirectory() as td:
            vf_fake = Path(td) / "vf"
            ft_fake = Path(td) / "ft"
            st_fake = Path(td) / "strata.py"
            vl_fake = Path(td) / "python"
            gguf_fake = Path(td) / "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
            st_dir = Path(td) / "Qwen2.5-7B-Instruct-AWQ"
            st_dir.mkdir()
            for p in (vf_fake, ft_fake, st_fake, vl_fake, gguf_fake):
                p.write_bytes(b"0" * 512)
            cfg = CosmicConfig(
                volta_vf_bin=str(vf_fake),
                freetoken_bin=str(ft_fake),
                strata_bin=str(st_fake),
                vllm_python=str(vl_fake),
                strata_data_dir=str(Path(td) / "strata-data"),
            )
            with mock.patch.dict(os.environ, {"COSMICVLLM_EDITION": "linux"}):
                # FreeToken on Volta gets PTXAS register cap + float16 + triton + 2GB JIT cache
                spec_ft = resolve_launch_spec(
                    model={
                        "id": "m_ft", "name": "Qwen3.6-35B-A3B", "path": str(gguf_fake),
                        "format": "gguf", "is_moe": True, "size_gib": 21.3,
                        "host_gpu_name": "Tesla V100-SXM2-16GB", "host_has_volta_gpu": True,
                    },
                    cfg=cfg, port=18091, engine_override="cosmic_turbo",
                )
                self.assertEqual(spec_ft.env.get("CUDA_CACHE_MAXSIZE"), "2147483648")
                self.assertEqual(spec_ft.env.get("CUDA_MODULE_LOADING"), "LAZY")
                self.assertIn("--maxrregcount=192", spec_ft.env.get("PTXAS_OPTIONS", ""))
                self.assertIn("--dtype", spec_ft.command)
                self.assertIn("float16", spec_ft.command)
                self.assertIn("--attention-backend", spec_ft.command)
                self.assertIn("triton", spec_ft.command)

                # Strata on Volta gets STRATA_I8_SM70=0, STRATA_WATCHDOG_S=900, STRATA_Q36_BLAS_F32=1
                spec_st = resolve_launch_spec(
                    model={
                        "id": "m_st", "name": "Qwen3.6-35B-A3B", "path": str(gguf_fake),
                        "format": "gguf", "is_moe": True, "size_gib": 21.3,
                        "host_gpu_name": "Tesla V100-SXM2-16GB", "host_has_volta_gpu": True,
                    },
                    cfg=cfg, port=18092, engine_override="cosmic_compress",
                )
                self.assertEqual(spec_st.env.get("STRATA_I8_SM70"), "0")
                self.assertEqual(spec_st.env.get("STRATA_WATCHDOG_S"), "900")
                self.assertEqual(spec_st.env.get("STRATA_UPDATE_CHECK"), "0")
                self.assertIn("--data-dir", spec_st.stop_command or [])
                self.assertIn("STRATA_Q36_BLAS_F32=1", spec_st.command)

                # Strata skips unsupported qwen36 UD-Q2_K_XL tag instead of crashing
                from cosmicvllm.engines.adapters import _match_strata_model
                self.assertIsNone(_match_strata_model({
                    "name": "Qwen3.6-35B-A3B-UD-Q2_K_XL", "path": "/tmp/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf",
                    "is_moe": True, "size_gib": 11.7, "quant": "UD-Q2_K_XL",
                }))
                self.assertEqual(_match_strata_model({
                    "name": "Qwen3.6-35B-A3B-UD-Q4_K_XL", "path": "/tmp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
                    "is_moe": True, "size_gib": 21.3, "quant": "UD-Q4_K_XL",
                }), ("qwen36", "ud-q4_k_xl", False))

                # vLLM propagates -X utf8 so Windows multiprocessing.spawn child workers never hit GBK decode crash
                spec_vl = resolve_launch_spec(
                    model={
                        "id": "m_vl", "name": "Qwen2.5-7B-Instruct-AWQ", "path": str(st_dir),
                        "format": "safetensors", "is_moe": False, "size_gib": 5.2,
                        "host_gpu_name": "NVIDIA GeForce RTX 3080", "host_has_volta_gpu": False,
                    },
                    cfg=cfg, port=18093, engine_override="vllm",
                )
                self.assertEqual(spec_vl.command[:3], [str(vl_fake), "-X", "utf8"])

            # Windows + Tesla V100 native CUDA 12 sm_70 acceleration (no Linux vf needed)
            with mock.patch.dict(os.environ, {"COSMICVLLM_EDITION": "windows"}):
                from cosmicvllm.engines.adapters import pick_engine_for_model
                v100_win_moe = {
                    "id": "m_win_v100", "name": "Qwen3.6-35B-A3B", "path": str(gguf_fake),
                    "format": "gguf", "is_moe": True, "size_gib": 21.3,
                    "host_gpu_name": "Tesla V100-SXM2-16GB", "host_has_volta_gpu": True,
                }
                self.assertEqual(pick_engine_for_model(v100_win_moe, "max_speed", None, cfg), "cosmic_compress")
                spec_win_v100 = resolve_launch_spec(model=v100_win_moe, cfg=cfg, port=18095, engine_override="cosmic_compress")
                self.assertTrue(spec_win_v100.resolved_options.get("volta_windows_opt_active"))
                self.assertEqual(spec_win_v100.env.get("STRATA_I8_SM70"), "0")
                self.assertEqual(spec_win_v100.env.get("CUDA_CACHE_MAXSIZE"), "2147483648")
                self.assertIn("STRATA_Q36_BLAS_F32=1", spec_win_v100.command)

                # Windows + V100 vLLM strips sm_80+ marlin and forces FP16 + XFORMERS
                spec_win_vl = resolve_launch_spec(
                    model={
                        "id": "m_win_vl", "name": "Qwen2.5-7B-Instruct-AWQ", "path": str(st_dir),
                        "format": "safetensors", "is_moe": False, "size_gib": 5.2,
                        "host_gpu_name": "Tesla V100-PCIE-32GB", "host_has_volta_gpu": True,
                    },
                    cfg=cfg, port=18096, engine_override="vllm",
                    engine_config={"dtype": "bfloat16", "extra_args": "--quantization awq_marlin"},
                )
                self.assertTrue(spec_win_vl.resolved_options.get("volta_windows_opt_active"))
                self.assertIn("float16", spec_win_vl.command)
                self.assertNotIn("bfloat16", spec_win_vl.command)
                self.assertNotIn("awq_marlin", spec_win_vl.command)
                self.assertEqual(spec_win_vl.env.get("VLLM_ATTENTION_BACKEND"), "XFORMERS")

    def test_v45_five_gpu_calibrated_physics_and_mixed_gpu(self):
        from cosmicvllm.calculator import estimate_hardware_performance

        # 1. Heterogeneous V100 16G + RTX 4070 12G (28G Mixed) harmonic-mean layer-split physics
        mixed = estimate_hardware_performance(
            gpu_model="v100_sxm2_16g",
            gpu_count=1,
            extra_gpus=[{"gpu_model": "rtx_4070_12g", "gpu_count": 1}],
            ram_gb=64,
            pcie_gen=3,
            ram_type="ddr4",
            ram_channels=2,
            quant_level="q4",
            context_k=8,
            inference_mode="standard",
            edition="linux",
        )
        self.assertTrue(mixed["inputs"]["is_heterogeneous"])
        self.assertEqual(mixed["inputs"]["total_vram_gib"], 28)
        self.assertEqual(mixed["inputs"]["gpu_count"], 2)
        m27_mixed = next(m for m in mixed["models"] if m["id"] == "m-27b")
        m35_mixed = next(m for m in mixed["models"] if m["id"] == "m-35b-moe")
        # Real silicon measured: 27B Dense = 31.56 tok/s, 35B MoE = 105.80 tok/s
        self.assertGreaterEqual(m27_mixed["decode_tps"], 26.0)
        self.assertLessEqual(m27_mixed["decode_tps"], 36.0)
        self.assertGreaterEqual(m35_mixed["decode_tps"], 92.0)
        self.assertLessEqual(m35_mixed["decode_tps"], 122.0)

        # 2. Matched 8K, 125B Q2, 3080 20G + 128G (DDR4 4ch assumed).
        # Compare automatic placement, not the deliberately CPU-heavy run.
        c3080_125_comp = estimate_hardware_performance(
            gpu_model="rtx_3080_20g", ram_gb=128, pcie_gen=3, ram_type="ddr4", ram_channels=4,
            quant_level="q2", context_k=8, inference_mode="cosmic_compress",
        )
        c3080_125_std = estimate_hardware_performance(
            gpu_model="rtx_3080_20g", ram_gb=128, pcie_gen=3, ram_type="ddr4", ram_channels=4,
            quant_level="q2", context_k=8, inference_mode="standard",
        )
        m125_comp = next(m for m in c3080_125_comp["models"] if m["id"] == "m-125b-moe")
        m125_std = next(m for m in c3080_125_std["models"] if m["id"] == "m-125b-moe")
        self.assertEqual(m125_comp["weight_source"], "file")
        self.assertAlmostEqual(m125_comp["size_gib"], 61.86, places=2)
        self.assertAlmostEqual(m125_std["decode_tps"], 15.78, delta=3.15)
        self.assertAlmostEqual(m125_comp["decode_tps"], 79.15, delta=15.83)

        # 3. API accepts extra_gpus for heterogeneous rigs
        resp = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "v100_sxm2_16g", "gpu_count": 1,
            "extra_gpus": [{"gpu_model": "rtx_4070_12g", "gpu_count": 1}],
            "ram_gb": 64, "quant_level": "q4",
        })
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["inputs"]["total_vram_gib"], 28)


if __name__ == "__main__":
    unittest.main(verbosity=2)
