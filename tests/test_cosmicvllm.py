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
        cls.unauth_client = TestClient(cls.unauth_app)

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
        cls.client = TestClient(cls.app)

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

        # Gate-info exposes locked bound account identity safely
        gi = self.client.get("/api/account/gate-info", headers=hdrs).json()
        self.assertTrue(gi["is_remote"])
        self.assertTrue(gi["logged_in"])
        self.assertFalse(gi["remote_unlocked"])
        self.assertEqual(gi["bound_account"]["username"], "test-user")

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
        r_ok = self.client.get("/api/engines", headers=hdrs, cookies={"cvllm_remote_session": cookie_val})
        self.assertEqual(r_ok.status_code, 200)

        # Updating PIN on host immediately invalidates old remote cookie
        upd = self.client.post("/api/account/dashboard-pin", json={"pin": "246810"})
        self.assertEqual(upd.status_code, 200)
        r_revoked = self.client.get("/api/engines", headers=hdrs, cookies={"cvllm_remote_session": cookie_val})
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
        # v2.4.0: cosmic_universe is shown transparently on Windows as Linux-exclusive
        self.assertEqual(win_ids, {"cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm", "standard"})
        win_uni = next(e for e in win["engines"] if e["id"] == "cosmic_universe")
        self.assertFalse(win_uni["available"])
        self.assertFalse(win_uni["available_on_edition"])
        self.assertTrue(win_uni["linux_exclusive"])

        lin = self.client.get("/api/engines?edition=linux").json()
        lin_ids = {e["id"] for e in lin["engines"]}
        self.assertEqual(lin_ids, {"cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm", "standard"})
        lin_uni = next(e for e in lin["engines"] if e["id"] == "cosmic_universe")
        self.assertTrue(lin_uni["available_on_edition"])

        for payload in (win, lin):
            blob = json.dumps(payload, ensure_ascii=False).lower()
            self.assertNotIn("strata", blob)
            self.assertNotIn("freetoken", blob)
            self.assertNotIn("ktransformers", blob)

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

    def test_calculator_44_gpus_05b_to_3000b_and_concurrency(self):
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

        self.assertEqual(len(r["catalog"]["gpus"]), 54)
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

                    # With native CUDA core discovered, all 4 GGUF engines are usable immediately!
                    engs = detect_all_engines(cfg, edition="linux")
                    for eid in ("cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"):
                        e = next(x for x in engs if x["id"] == eid)
                        self.assertTrue(e["available"], f"{eid} should be available via native_builtin")
                        self.assertEqual(e["runtime_tier"], "native_builtin")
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
                    for eid in ("cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"):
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

        # 3. 3080 20G + 63G DDR4 4ch on 125B MoE realistic (10-30 tok/s) & GPU Unlock prefill +38%
        m125 = next(m for m in ctx8["models"] if m["id"] == "m-125b-moe")
        self.assertGreaterEqual(m125["decode_tps"], 10.0)
        self.assertLessEqual(m125["decode_tps"], 30.0)

        ctx8_unlock = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "rtx_3080_20g", "gpu_count": 1, "ram_gb": 63,
            "pcie_gen": 3, "ram_type": "ddr4", "ram_channels": 4,
            "quant_level": "q4", "concurrency": 1, "context_k": 8, "linux_gpu_unlock": True, "edition": "linux",
        }).json()
        m27_u = next(m for m in ctx8_unlock["models"] if m["id"] == "m-27b")
        self.assertGreater(m27_u["prefill_tps"], m27_8["prefill_tps"] * 1.30)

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
            r = self.client.post(path, headers=hdrs, json=payload)
            self.assertEqual(r.status_code, 401, f"{path} must block locked remote caller")
            self.assertEqual(r.json()["detail"], "REMOTE_UNLOCK_REQUIRED")

        # 5 wrong PIN attempts from same IP must trigger 429 lockout
        for i in range(4):
            r_bad = self.client.post("/api/account/remote-unlock", headers=hdrs, json={"method": "pin", "pin": "000001"})
            self.assertEqual(r_bad.status_code, 400, f"attempt {i + 1} expected 400")
        r_lock = self.client.post("/api/account/remote-unlock", headers=hdrs, json={"method": "pin", "pin": "000001"})
        self.assertEqual(r_lock.status_code, 429)
        r_still_locked = self.client.post("/api/account/remote-unlock", headers=hdrs, json={"method": "pin", "pin": "000001"})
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

                # Non-Strata dense model cleanly falls back to native llama.cpp core instead of crashing Strata
                spec_dense = resolve_launch_spec(
                    model={"name": "gemma-4-E2B_q4_0-it", "path": str(root / "gemma.gguf"), "format": "gguf", "shards": 1, "is_moe": False},
                    cfg=cfg,
                    port=18089,
                    engine_override="cosmic_compress",
                )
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
        self.assertGreater(m8_5080["decode_tps"], 130.0)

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

        # 1. macOS edition engines & plugins: zero third-party leak & zero NVIDIA missing-driver nag
        mac_eng = self.client.get("/api/engines?edition=macos").json()
        self.assertEqual(mac_eng["edition"], "macos")
        mac_ids = [e["id"] for e in mac_eng["engines"]]
        self.assertEqual(mac_ids, ["cosmic_turbo", "cosmic_compress", "vllm", "standard"])
        turbo = next(e for e in mac_eng["engines"] if e["id"] == "cosmic_turbo")
        self.assertIn("苹果超频", turbo["name"])
        self.assertTrue(turbo["supports_anthropic"])

        mac_plg = self.client.get("/api/plugins?edition=macos").json()
        self.assertEqual(mac_plg["edition"], "macos")
        drv_chk = next(c for c in mac_plg["doctor"]["checks"] if c["id"] == "driver")
        self.assertEqual(drv_chk["status"], "ok")
        self.assertIn("Metal", drv_chk["value"])

        for payload in (mac_eng, mac_plg):
            blob = json.dumps(payload, ensure_ascii=False).lower()
            for forbidden in ("rapid-mlx", "vllm-mlx", "omlx", "mlx-lm", "llama.cpp", "llama-factory", "multi-turboquant", "strata", "freetoken", "ktransformers"):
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
            self.assertEqual(found[0]["quant"], "4-bit MLX")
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

        # 3. Apple Silicon Unified Memory calculator (zero double-counting + Apple turbo boost)
        r_m4 = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "apple_m4_16g", "ram_gb": 16, "context_tier": "mid", "inference_mode": "cosmic_turbo", "edition": "macos",
        }).json()
        r_m4_std = self.client.post("/api/calculator/estimate", json={
            "gpu_model": "apple_m4_16g", "ram_gb": 16, "context_tier": "mid", "inference_mode": "standard", "edition": "macos",
        }).json()
        self.assertLessEqual(r_m4["summary"]["unified_pool_gib"], 16.0)
        m8_turbo = next(m for m in r_m4["models"] if m["id"] == "m-8b")
        m8_std = next(m for m in r_m4_std["models"] if m["id"] == "m-8b")
        self.assertEqual(m8_turbo["status"], "ready")
        self.assertGreater(m8_turbo["decode_tps"], m8_std["decode_tps"] * 1.5)
        calc_blob = json.dumps(r_m4, ensure_ascii=False).lower()
        self.assertNotIn("llama.cpp", calc_blob)
        self.assertNotIn("turboquant", calc_blob)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
