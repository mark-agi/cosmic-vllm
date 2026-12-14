import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from fastapi.testclient import TestClient

from cosmicvllm.api import create_app


def test_cosmicvllm_update_check_and_download_with_failover_and_sha256(tmp_path, monkeypatch):
    payload = b"cosmicvllm-fake-installer-binary-4.1.0"
    sha256 = hashlib.sha256(payload).hexdigest()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/manifest.json":
                manifest = {
                    "app": "Cosmic vLLM",
                    "version": "9.9.9",
                    "release_notes": "测试自动更新与 SHA-256 校验",
                    "platforms": {
                        "win32-x64": {
                            "url": f"http://127.0.0.1:{self.server.server_port}/broken.exe",
                            "mirrors": [f"http://127.0.0.1:{self.server.server_port}/good.exe"],
                            "filename": "CosmicVLLM-Windows-9.9.9-x64-Setup.exe",
                            "kind": "nsis",
                            "size": len(payload),
                            "sha256": sha256,
                        },
                        "darwin-arm64": {
                            "url": f"http://127.0.0.1:{self.server.server_port}/good.dmg",
                            "filename": "CosmicVLLM-macOS-9.9.9-arm64.dmg",
                            "kind": "dmg",
                            "size": len(payload),
                            "sha256": sha256,
                        },
                    },
                }
                body = json.dumps(manifest).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/broken.exe":
                self.send_response(451)
                self.end_headers()
            elif self.path in ("/good.exe", "/good.dmg"):
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        from cosmicvllm import api
        monkeypatch.setenv("COSMICVLLM_EDITION", "windows")
        def allow_fixture(url):
            assert url.startswith(f"http://127.0.0.1:{port}/")
        monkeypatch.setattr(api, "_check_update_url", allow_fixture)
        monkeypatch.setenv("COSMICVLLM_UPDATE_URL", f"http://127.0.0.1:{port}/manifest.json")
        app = create_app(data_dir=tmp_path)
        client = TestClient(app, client=("127.0.0.1", 50000))

        res = client.get("/api/app/update-check?edition=windows")
        assert res.status_code == 200
        info = res.json()
        assert info["has_update"] is True
        assert info["latest_version"] == "9.9.9"
        assert info["kind"] == "nsis"
        assert info["mirrors"] == [f"http://127.0.0.1:{port}/good.exe"]

        dl = client.post(
            "/api/app/update-download",
            json={
                "download_url": info["download_url"],
                "mirrors": info["mirrors"],
                "version": info["latest_version"],
                "filename": info["filename"],
                "sha256": info["sha256"],
            },
        )
        assert dl.status_code == 200

        status = {}
        for _ in range(50):
            status = client.get("/api/app/update-status").json()
            if status["status"] in ("ready", "error"):
                break
            time.sleep(0.05)

        assert status["status"] == "ready", status
        assert status["sha256_verified"] is True
        assert (tmp_path / "updates" / "CosmicVLLM-Windows-9.9.9-x64-Setup.exe").read_bytes() == payload

        # Second call hits local SHA-256 verified cache immediately
        cached = client.post(
            "/api/app/update-download",
            json={
                "download_url": info["download_url"],
                "mirrors": info["mirrors"],
                "version": info["latest_version"],
                "filename": info["filename"],
                "sha256": info["sha256"],
            },
        ).json()
        assert cached["status"] == "ready"
        assert cached["sha256_verified"] is True
    finally:
        srv.shutdown()
        srv.server_close()
