"""R2 tests: end-to-end download reliability, cross-mirror failover, grouping, and strict de-branding."""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from cosmicvllm import downloads, gguf, hub, library, load_timing, quickstart, supervisor
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters

GGUF_VALID = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + (
    struct.pack("<Q", len(b"general.architecture")) + b"general.architecture"
    + struct.pack("<I", 8)
    + struct.pack("<Q", len(b"qwen3")) + b"qwen3"
) + bytes(range(256)) * 16

FORBIDDEN_TERMS = (
    "strata",
    "freetoken",
    "free token",
    "llama.cpp",
    "llama-server",
    "llama-cli",
    "ktransformers",
    "kt-kernel",
    "kt_kernel",
    "ninfer",
    "volta forever",
    "volta-forever",
    "turboquant",
    "dflash",
    "mlx",
)


def _assert_debranded(text: str) -> None:
    low = (text or "").lower()
    for term in FORBIDDEN_TERMS:
        assert term not in low, f"Leaked forbidden term {term!r} in {text!r}"
    assert not supervisor.re.search(r"(?<![a-z0-9_.])vllm(?![a-z0-9_])(?!-tunnel)", low), (
        f"Leaked raw 'vllm' in {text!r}"
    )


def _wait_task(manager: downloads.DownloadManager, task_id: str, timeout: float = 6.0) -> dict:
    deadline = time.monotonic() + timeout
    last = {}
    while time.monotonic() < deadline:
        for t in manager.list_tasks():
            if t["id"] == task_id:
                last = t
                if t["status"] in ("completed", "failed", "cancelled"):
                    return t
        time.sleep(0.01)
    pytest.fail(f"Download task {task_id} did not finish: {last!r}")


# ---------------------------------------------------------------------------
# 1. Cross-mirror alternate_urls in hub.py & downloads.py
# ---------------------------------------------------------------------------


def test_hub_populates_alternate_urls_and_sanitizes_tags(monkeypatch):
    ms_payload = {
        "Data": {
            "Files": [
                {"Type": "blob", "Path": "Qwen3-8B-Q4_K_M.gguf", "Size": 4096, "Sha256": "abc"},
                {"Type": "blob", "Path": "config.json", "Size": 120, "Sha256": "def"},
            ]
        }
    }
    monkeypatch.setattr(hub, "open_url_resilient", lambda *a, **k: io.BytesIO(json.dumps(ms_payload).encode()))
    ms_listed = hub.list_modelscope_files("Qwen/Qwen3-8B-GGUF", {})
    assert ms_listed["files"][0]["alternate_urls"] == [
        "https://hf-mirror.com/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
        "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
    ]
    assert ms_listed["companion_files"][0]["alternate_urls"] == [
        "https://hf-mirror.com/Qwen/Qwen3-8B-GGUF/resolve/main/config.json",
        "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/config.json",
    ]

    hf_payload = [
        {"type": "file", "path": "Qwen3-8B-Q4_K_M.gguf", "size": 4096, "lfs": {"oid": "abc"}},
        {"type": "file", "path": "tokenizer.json", "size": 240, "lfs": {"oid": "ghi"}},
    ]
    monkeypatch.setattr(hub, "_hf_fetch_json_parallel", lambda *a, **k: (hf_payload, "https://hf-mirror.com"))
    hf_listed = hub.list_huggingface_files("Qwen/Qwen3-8B-GGUF", {}, mirror="https://hf-mirror.com")
    assert hf_listed["files"][0]["alternate_urls"] == [
        "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
        "https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf",
    ]
    assert hf_listed["companion_files"][0]["alternate_urls"] == [
        "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/tokenizer.json",
        "https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/tokenizer.json",
    ]

    tags = hub._sanitize_public_tags([
        "qwen", "Strata", "FreeToken", "llama.cpp", "llama-server", "vLLM",
        "KTransformers", "kt-kernel", "MLX", "ninfer", "Volta-Forever", "TurboQuant", "DFlash", "MoE",
    ])
    assert tags == ["qwen", "MoE"]


def test_download_task_stores_and_derives_alternate_urls(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})())
    dm = downloads.DownloadManager(tmp_path)
    t1 = dm.start(
        "modelscope",
        "Qwen/Demo-GGUF",
        "demo.gguf",
        "https://modelscope.cn/models/Qwen/Demo-GGUF/resolve/master/demo.gguf",
        str(tmp_path),
    )
    assert t1["alternate_urls"] == [
        "https://hf-mirror.com/Qwen/Demo-GGUF/resolve/main/demo.gguf",
        "https://huggingface.co/Qwen/Demo-GGUF/resolve/main/demo.gguf",
    ]
    t2 = dm.start(
        "huggingface",
        "Qwen/Demo-GGUF",
        "demo2.gguf",
        "http://127.0.0.1:9999/demo2.gguf",
        str(tmp_path),
        alternate_urls=["http://127.0.0.1:9998/demo2.gguf"],
    )
    assert t2["alternate_urls"] == ["http://127.0.0.1:9998/demo2.gguf"]


# ---------------------------------------------------------------------------
# 2. Mid-transfer cross-mirror failover + ETag/total_bytes offset guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_mode", ["403", "429", "503", "read_timeout", "remote_protocol"])
def test_mid_transfer_stream_failover_preserves_offset_when_etag_matches(tmp_path, monkeypatch, fail_mode):
    monkeypatch.setattr(downloads, "CHUNK_SIZE", 64 * 1024)
    monkeypatch.setattr(downloads, "READ_SLICE", 512)
    payload = GGUF_VALID
    split_at = 1024
    calls = []

    class FakeResp(io.BytesIO):
        def __init__(self, data: bytes, status: int, headers: dict[str, str], raise_after: Exception | None = None):
            super().__init__(data)
            self.status = status
            self.headers = headers
            self._raise_after = raise_after
            self._read_calls = 0

        def getcode(self):
            return self.status

        def read(self, n=-1):
            chunk = super().read(n)
            if not chunk and self._raise_after is not None:
                raise self._raise_after
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_open(req, timeout=25):
        url = req.full_url
        rng = req.get_header("Range")
        calls.append((url, rng))
        if "mirror1" in url:
            if fail_mode in ("403", "429", "503"):
                # Serve partial first if not failed immediately, or fail on second read
                err = httpx.ReadTimeout("timed out") if False else None
                if fail_mode == "403":
                    # Simulate mid-stream cut + 403 on resume or immediate 403
                    return FakeResp(
                        payload[:split_at],
                        200,
                        {"Content-Length": str(len(payload)), "ETag": '"etag-match"'},
                        raise_after=downloads.urllib.error.HTTPError(url, 403, "Forbidden", {}, None),
                    )
                if fail_mode == "429":
                    return FakeResp(
                        payload[:split_at],
                        200,
                        {"Content-Length": str(len(payload)), "ETag": '"etag-match"'},
                        raise_after=downloads.urllib.error.HTTPError(url, 429, "Rate Limit", {}, None),
                    )
                return FakeResp(
                    payload[:split_at],
                    200,
                    {"Content-Length": str(len(payload)), "ETag": '"etag-match"'},
                    raise_after=downloads.urllib.error.HTTPError(url, 503, "Unavailable", {}, None),
                )
            if fail_mode == "read_timeout":
                return FakeResp(
                    payload[:split_at],
                    200,
                    {"Content-Length": str(len(payload)), "ETag": '"etag-match"'},
                    raise_after=httpx.ReadTimeout("mid-stream timeout"),
                )
            return FakeResp(
                payload[:split_at],
                200,
                {"Content-Length": str(len(payload)), "ETag": '"etag-match"'},
                raise_after=httpx.RemoteProtocolError("peer closed"),
            )
        # Mirror 2
        if req.get_method() == "HEAD":
            return FakeResp(b"", 200, {"Content-Length": str(len(payload)), "ETag": '"etag-match"'})
        assert rng == f"bytes={split_at}-", f"Expected preserved offset bytes={split_at}-, got {rng!r}"
        return FakeResp(
            payload[split_at:],
            206,
            {
                "Content-Length": str(len(payload) - split_at),
                "Content-Range": f"bytes {split_at}-{len(payload) - 1}/{len(payload)}",
                "ETag": '"etag-match"',
            },
        )

    monkeypatch.setattr(downloads, "open_url_resilient", fake_open)
    dm = downloads.DownloadManager(tmp_path)
    task = dm.start(
        "modelscope",
        "org/demo",
        "model.gguf",
        "https://mirror1.example/model.gguf",
        str(tmp_path),
        total_bytes=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        alternate_urls=["https://mirror2.example/model.gguf"],
    )
    res = _wait_task(dm, task["id"])
    assert res["status"] == "completed", res["error"]
    assert Path(res["dest_path"]).read_bytes() == payload
    assert any("mirror2" in u and r == f"bytes={split_at}-" for u, r in calls)


def test_mid_transfer_failover_resets_partial_when_etag_mismatches(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "CHUNK_SIZE", 64 * 1024)
    monkeypatch.setattr(downloads, "READ_SLICE", 512)
    old_payload = b"GGUF" + b"A" * 4096
    new_payload = GGUF_VALID
    dest = tmp_path / "demo" / "model.gguf"
    dest.parent.mkdir()
    dest.write_bytes(b"existing-untouched")
    calls = []

    class FakeResp(io.BytesIO):
        def __init__(self, data: bytes, status: int, headers: dict[str, str], err: Exception | None = None):
            super().__init__(data)
            self.status = status
            self.headers = headers
            self._err = err

        def getcode(self):
            return self.status

        def read(self, n=-1):
            c = super().read(n)
            if not c and self._err is not None:
                raise self._err
            return c

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_open(req, timeout=25):
        url = req.full_url
        rng = req.get_header("Range")
        calls.append((url, rng))
        if "mirror1" in url:
            return FakeResp(
                old_payload[:1024],
                200,
                {"Content-Length": str(len(new_payload)), "ETag": '"etag-old"'},
                err=httpx.ReadTimeout("timeout on mirror1"),
            )
        if req.get_method() == "HEAD":
            return FakeResp(b"", 200, {"Content-Length": str(len(new_payload)), "ETag": '"etag-new"'})
        assert rng is None, f"ETag mismatch must reset offset instead of sending Range={rng!r}"
        return FakeResp(
            new_payload,
            200,
            {"Content-Length": str(len(new_payload)), "ETag": '"etag-new"'},
        )

    monkeypatch.setattr(downloads, "open_url_resilient", fake_open)
    dm = downloads.DownloadManager(tmp_path)
    task = dm.start(
        "modelscope",
        "org/demo",
        "model.gguf",
        "https://mirror1.example/model.gguf",
        str(tmp_path),
        total_bytes=len(new_payload),
        expected_sha256=hashlib.sha256(new_payload).hexdigest(),
        alternate_urls=["https://mirror2.example/model.gguf"],
    )
    res = _wait_task(dm, task["id"])
    assert res["status"] == "completed", res["error"]
    assert dest.read_bytes() == new_payload


def test_chunked_mid_transfer_failover_across_mirrors(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "CHUNK_SIZE", 1024)
    monkeypatch.setattr(downloads, "READ_SLICE", 256)
    monkeypatch.setattr(downloads, "WORKERS", 1)
    monkeypatch.setattr(downloads, "_build_pooled_clients", lambda *a, **k: None)
    payload = GGUF_VALID  # > 1024 bytes => multi-chunk
    mirror2_ranges = []

    class Handler1(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("ETag", '"chunk-etag"')
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range") or ""
            s, e = map(int, rng.removeprefix("bytes=").split("-"))
            if s >= 1024:
                self.send_error(429, "Too Many Requests")
                return
            body = payload[s : e + 1]
            self.send_response(206)
            self.send_header("ETag", '"chunk-etag"')
            self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class Handler2(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("ETag", '"chunk-etag"')
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range") or ""
            mirror2_ranges.append(rng)
            s, e = map(int, rng.removeprefix("bytes=").split("-"))
            body = payload[s : e + 1]
            self.send_response(206)
            self.send_header("ETag", '"chunk-etag"')
            self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    s1 = ThreadingHTTPServer(("127.0.0.1", 0), Handler1)
    s2 = ThreadingHTTPServer(("127.0.0.1", 0), Handler2)
    t1 = threading.Thread(target=s1.serve_forever, args=(0.02,), daemon=True)
    t2 = threading.Thread(target=s2.serve_forever, args=(0.02,), daemon=True)
    t1.start()
    t2.start()
    try:
        dm = downloads.DownloadManager(tmp_path)
        task = dm.start(
            "modelscope",
            "org/demo",
            "chunked.gguf",
            f"http://127.0.0.1:{s1.server_port}/chunked.gguf",
            str(tmp_path),
            total_bytes=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
            alternate_urls=[f"http://127.0.0.1:{s2.server_port}/chunked.gguf"],
        )
        res = _wait_task(dm, task["id"])
        assert res["status"] == "completed", res["error"]
        assert Path(res["dest_path"]).read_bytes() == payload
        assert "bytes=0-1023" not in mirror2_ranges
    finally:
        s1.shutdown()
        s2.shutdown()
        t1.join(2)
        t2.join(2)


# ---------------------------------------------------------------------------
# 3. Pre-flight & integrity rejections + zero-byte .part cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "endpoint,filename,body,content_type",
    [
        ("/html", "model.gguf", b"<!DOCTYPE html><html><body>502</body></html>", "text/html"),
        ("/json-err", "model.gguf", b'{"error":"unauthorized","status":401}', "application/json"),
        ("/lfs", "model.gguf", b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n", "text/plain"),
        ("/empty", "model.gguf", b"", "application/octet-stream"),
    ],
)
def test_preflight_rejects_html_json_lfs_empty_and_cleans_part(tmp_path, endpoint, filename, body, content_type):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
    th.start()
    try:
        dest = tmp_path / "demo" / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"keep-original")
        dm = downloads.DownloadManager(tmp_path)
        task = dm.start("modelscope", "org/demo", filename, f"http://127.0.0.1:{srv.server_port}{endpoint}", str(tmp_path))
        res = _wait_task(dm, task["id"])
        assert res["status"] == "failed"
        assert dest.read_bytes() == b"keep-original"
        part = Path(str(dest) + ".part")
        assert not part.exists() or part.stat().st_size > 0
    finally:
        srv.shutdown()
        th.join(2)


# ---------------------------------------------------------------------------
# 4. Multi-file grouping (group_id), single-click shard retry, and library gate
# ---------------------------------------------------------------------------


def test_multi_shard_group_progress_retry_and_library_gate(tmp_path):
    shard1 = GGUF_VALID
    shard2 = GGUF_VALID + b"\x01" * 256
    mmproj = GGUF_VALID + b"\x02" * 128
    fail_shard2 = [True]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            if "00002-of-" in self.path and fail_shard2[0]:
                self.send_error(404)
                return
            data = shard1 if "00001-of-" in self.path else (shard2 if "00002-of-" in self.path else mmproj)
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()

        def do_GET(self):
            if "00002-of-" in self.path and fail_shard2[0]:
                self.send_error(404)
                return
            data = shard1 if "00001-of-" in self.path else (shard2 if "00002-of-" in self.path else mmproj)
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        dm = downloads.DownloadManager(tmp_path)
        grp = dm.start_group(
            "modelscope",
            "org/Qwen3-30B-GGUF",
            [
                {
                    "name": "Qwen3-30B-Q4_K_M-00001-of-00002.gguf",
                    "size_bytes": len(shard1),
                    "sha256": hashlib.sha256(shard1).hexdigest(),
                    "download_url": f"{base}/Qwen3-30B-Q4_K_M-00001-of-00002.gguf",
                },
                {
                    "name": "Qwen3-30B-Q4_K_M-00002-of-00002.gguf",
                    "size_bytes": len(shard2),
                    "sha256": hashlib.sha256(shard2).hexdigest(),
                    "download_url": f"{base}/Qwen3-30B-Q4_K_M-00002-of-00002.gguf",
                },
                {
                    "name": "mmproj-F16.gguf",
                    "size_bytes": len(mmproj),
                    "sha256": hashlib.sha256(mmproj).hexdigest(),
                    "download_url": f"{base}/mmproj-F16.gguf",
                },
            ],
            str(tmp_path),
        )
        gid = grp["group_id"]
        # Wait until shard 1 + mmproj complete and shard 2 fails
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            cur = dm.get_group(gid)
            assert cur is not None
            if cur["status"] == "failed" and cur["completed_files"] == 2:
                break
            time.sleep(0.01)
        cur = dm.get_group(gid)
        assert cur["status"] == "failed"
        assert cur["group_total_bytes"] == len(shard1) + len(shard2) + len(mmproj)
        assert cur["group_downloaded_bytes"] == len(shard1) + len(mmproj)
        assert len(cur["failed_shard_ids"]) == 1

        # Library must NOT mark partial sharded model as complete_shards=True
        scanned_partial = library.scan_library([str(tmp_path)], {}, dm.list_tasks())
        assert len(scanned_partial) == 1
        assert scanned_partial[0]["complete_shards"] is False

        # One-click retry of failed shard
        fail_shard2[0] = False
        dm.retry_group(gid)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            cur = dm.get_group(gid)
            if cur["status"] == "completed":
                break
            time.sleep(0.01)
        assert cur["status"] == "completed"
        assert cur["group_downloaded_bytes"] == cur["group_total_bytes"]

        # Library now passes size + header verification -> complete_shards = True
        scanned_ok = library.scan_library([str(tmp_path)], {}, dm.list_tasks())
        assert len(scanned_ok) == 1
        assert scanned_ok[0]["complete_shards"] is True
        assert scanned_ok[0]["shards"] == 2

        # Corrupting shard 2 header flips complete_shards back to False
        s2_path = tmp_path / "Qwen3-30B-GGUF" / "Qwen3-30B-Q4_K_M-00002-of-00002.gguf"
        s2_path.write_bytes(b"NOT_GGUF_HEADER_CORRUPTED" + b"\x00" * 100)
        scanned_bad = library.scan_library([str(tmp_path)], {})
        assert scanned_bad[0]["complete_shards"] is False
    finally:
        srv.shutdown()
        th.join(2)


def test_safetensors_group_and_library_complete_shards_gate(tmp_path):
    st_dir = tmp_path / "Qwen3-8B-FP8"
    st_dir.mkdir()
    (st_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (st_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    (st_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    (st_dir / "model-00001-of-00002.safetensors").write_bytes(b"x" * 2048)

    # Missing shard 2 -> complete_shards must be False
    rows = library.scan_library([str(tmp_path)], {})
    assert len(rows) == 1 and rows[0]["complete_shards"] is False

    # Adding shard 2 completes the group -> complete_shards True
    (st_dir / "model-00002-of-00002.safetensors").write_bytes(b"y" * 2048)
    rows_ok = library.scan_library([str(tmp_path)], {})
    assert rows_ok[0]["complete_shards"] is True

    # Presence of .part keeps complete_shards False
    (st_dir / "model-00002-of-00002.safetensors.part").write_bytes(b"partial")
    rows_part = library.scan_library([str(tmp_path)], {})
    assert rows_part[0]["complete_shards"] is False


# ---------------------------------------------------------------------------
# 5. Windows safe atomic replace with bounded exponential backoff
# ---------------------------------------------------------------------------


def test_windows_atomic_replace_permission_error_exponential_backoff(tmp_path):
    src = tmp_path / "model.gguf.part"
    dst = tmp_path / "model.gguf"
    src.write_bytes(b"data")
    waits: list[float] = []

    class FakeEvent:
        def is_set(self) -> bool:
            return False

        def wait(self, sec: float) -> bool:
            waits.append(sec)
            return False

    attempts = {"n": 0}
    real_replace = os.replace

    def flaky_replace(a, b):
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise PermissionError("WinError 32 AV scan lock")
        return real_replace(a, b)

    with patch("cosmicvllm.downloads.os.replace", side_effect=flaky_replace):
        downloads._atomic_replace_with_backoff(str(src), str(dst), FakeEvent())

    assert dst.read_bytes() == b"data"
    assert not src.exists()
    assert waits == [0.1, 0.2, 0.4]
    assert all(0.1 <= w <= 2.0 for w in waits)


# ---------------------------------------------------------------------------
# 6. Strict Backend De-Branding (supervisor.py, quickstart.py, load_timing.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "engine_id,driver,expected_display",
    [
        ("cosmic_turbo", "turbo_core", "Cosmic 极速引擎"),
        ("cosmic_compress", "compress_core", "Cosmic 均衡引擎"),
        ("cosmic_universe", "universe_core", "Cosmic 压缩引擎"),
        ("cosmic_hyper", "hyper_core", "Cosmic 专核引擎"),
        ("standard", "native_cuda_core", "Cosmic 原生推理核"),
        ("vllm", "vllm_core", "Cosmic 并发推理核"),
        ("vllm", "cosmic_apple_mlx", "Cosmic 苹果极速引擎"),
    ],
)
def test_model_slot_to_dict_debranded_and_preserves_internal_keys(engine_id, driver, expected_display):
    spec = adapters.EngineLaunchSpec(
        engine_id=engine_id,
        internal_driver=driver,
        command=[],
        resolved_options={
            "context_length": 8192,
            "actual_backend": "Strata",
            "plan_summary": "Using FreeToken + Strata + llama.cpp + TurboQuant",
            "plan_warning": "DFlash draft ignored for vLLM",
        },
    )
    slot = supervisor.ModelSlot("s1", spec, {"id": "m1", "name": "Qwen3-8B", "size_gib": 4.5}, "balanced")
    slot.error = "llama-server failed with KTransformers and MLX"
    slot.error_tail = ["Strata error: ninfer / Volta Forever / kt-kernel"]
    d = slot.to_dict(is_primary=True)

    assert d["engine_id"] == engine_id
    assert d["backend_driver"] == driver
    assert d["backend_display"] == expected_display
    assert d["backend_name"] == expected_display
    assert expected_display in d["engine_label"]
    for field_name in ("engine_label", "backend_display", "backend_name", "load_stage", "plan_summary", "plan_warning", "error"):
        _assert_debranded(str(d[field_name]))
    for line in d["error_tail"]:
        _assert_debranded(line)
    _assert_debranded(str(d["options"].get("actual_backend") or ""))


def test_supervisor_log_redactions_and_scrub_customer_text():
    dirty = (
        "Launching llama.cpp / llama-server.exe / llama-cli via FreeToken, Strata, vLLM, "
        "KTransformers kt-kernel, ninfer, Volta Forever, MLX (vllm-mlx / omlx / mlx-lm), "
        "TurboQuant, and DFlash inside Cosmic vLLM; internal route /vllm-tunnel/ and ai.cosmic.vllm stay intact."
    )
    clean_log = supervisor._sanitize_log(dirty)
    _assert_debranded(clean_log)
    assert "/vllm-tunnel/" in clean_log
    assert "ai.cosmic.vllm" in clean_log

    clean_customer = load_timing.scrub_customer_text(dirty)
    _assert_debranded(clean_customer)
    assert "Cosmic KV 压缩" in clean_customer
    assert "辅助预测权重" in clean_customer
    assert "Cosmic Factory" in clean_customer
    assert "/vllm-tunnel/" in clean_customer
    assert "ai.cosmic.vllm" in clean_customer
    assert supervisor.scrub_customer_text is load_timing.scrub_customer_text


def test_direct_stream_method_rotates_on_401_404_502_and_total_bytes_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "READ_SLICE", 512)
    payload_a = GGUF_VALID
    payload_b = GGUF_VALID + b"\x99" * 256
    dm = downloads.DownloadManager(tmp_path)
    part_path = str(tmp_path / "direct.gguf.part")
    task = downloads.DownloadTask(
        id="t-direct",
        source="modelscope",
        repo_id="org/demo",
        filename="direct.gguf",
        url="https://m1.example/direct.gguf",
        dest_path=str(tmp_path / "direct.gguf"),
        total_bytes=len(payload_a),
        alternate_urls=["https://m2.example/direct.gguf", "https://m3.example/direct.gguf"],
    )

    class R(io.BytesIO):
        def __init__(self, data, status, headers, err=None):
            super().__init__(data)
            self.status = status
            self.headers = headers
            self._err = err

        def getcode(self):
            return self.status

        def read(self, n=-1):
            c = super().read(n)
            if not c and self._err is not None:
                raise self._err
            return c

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    seen = []

    def fake_open(req, timeout=25):
        seen.append((req.full_url, req.get_header("Range")))
        if "m1" in req.full_url:
            return R(
                payload_a[:512],
                200,
                {"Content-Length": str(len(payload_a))},
                err=downloads.urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None),
            )
        if "m2" in req.full_url:
            raise downloads.urllib.error.HTTPError(req.full_url, 502, "Bad Gateway", {}, None)
        if req.get_header("Range"):
            return R(
                b"",
                206,
                {"Content-Range": f"bytes 512-{len(payload_b) - 1}/{len(payload_b)}"},
            )
        return R(payload_b, 200, {"Content-Length": str(len(payload_b))})

    monkeypatch.setattr(downloads, "open_url_resilient", fake_open)
    ev = downloads.threading.Event()
    dm._stream(task, ev, part_path)
    assert Path(part_path).read_bytes() == payload_b
    assert task.total_bytes == len(payload_b)
    assert any("m3" in u and r is None for u, r in seen)


def test_auxiliary_and_tiny_weight_and_legitimate_json_companion(tmp_path):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            body = b'{"model_type":"qwen3"}' if "config.json" in self.path else b"GGUF" + b"\x00" * 200
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if "config.json" in self.path else "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):
            body = b'{"model_type":"qwen3"}' if "config.json" in self.path else b"GGUF" + b"\x00" * 200
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if "config.json" in self.path else "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        dm = downloads.DownloadManager(tmp_path)
        # Standalone mmproj and dflash must raise AuxiliaryWeightError
        with pytest.raises(downloads.AuxiliaryWeightError):
            dm.start("modelscope", "org/demo", "mmproj-F16.gguf", f"{base}/mmproj-F16.gguf", str(tmp_path))
        with pytest.raises(downloads.AuxiliaryWeightError):
            dm.start_group(
                "modelscope",
                "org/demo",
                [
                    {"name": "main.gguf", "download_url": f"{base}/main.gguf"},
                    {"name": "dflash-draft.gguf", "download_url": f"{base}/dflash-draft.gguf"},
                ],
                str(tmp_path),
            )
        # Tiny <1KB .gguf weight must fail
        t_tiny = dm.start("modelscope", "org/demo", "tiny.gguf", f"{base}/tiny.gguf", str(tmp_path))
        assert _wait_task(dm, t_tiny["id"])["status"] == "failed"
        # Legitimate <1KB config.json companion must succeed
        t_cfg = dm.start("modelscope", "org/demo", "config.json", f"{base}/config.json", str(tmp_path))
        res_cfg = _wait_task(dm, t_cfg["id"])
        assert res_cfg["status"] == "completed", res_cfg["error"]
    finally:
        srv.shutdown()
        th.join(2)


def test_quickstart_labels_and_runtime_labels_debranded(monkeypatch):
    monkeypatch.setenv("COSMICVLLM_EDITION", "linux")
    monkeypatch.setattr(adapters, "get_install_states", lambda: {})
    monkeypatch.setattr(adapters, "turbo_compiler_missing", lambda _: False)
    monkeypatch.setattr(adapters, "supports_parallel_switch", lambda *a, **k: True)
    monkeypatch.setattr(
        CosmicConfig,
        "resolved_binaries",
        lambda _: {"llamacpp": "lc", "strata": "sc", "freetoken": "ft", "kt": "kt"},
    )
    monkeypatch.setattr(
        adapters,
        "detect_all_engines",
        lambda _: [
            {"id": e, "available": True, "formats": ["gguf"]}
            for e in ("standard", "cosmic_turbo", "cosmic_compress", "cosmic_universe")
        ],
    )
    hw = {
        "gpus": [{"index": 0, "name": "NVIDIA RTX 4090", "gpu_uuid": "GPU-0", "utilization_pct": 0, "vram_free_mib": 24576, "vram_total_mib": 24576}],
        "ram": {"total_gib": 64, "available_gib": 64},
        "is_apple_silicon": False,
        "total_vram_gib": 24.0,
    }
    models = [
        {"id": "m1", "name": "Qwen3-8B-Q4_K_M", "path": "/tmp/q.gguf", "params": "8B", "size_gib": 5.0, "format": "gguf", "complete_shards": True, "is_moe": False}
    ]
    choices = quickstart.recommendations(models, hw, CosmicConfig())
    assert choices
    labels = {c.public["mode"]: c.public["label"] for c in choices if not c.public.get("compatibility")}
    assert labels == {"max_speed": "速度模式", "balanced": "适中模式", "memory_tier": "压缩模式"}
    for c in choices:
        _assert_debranded(c.public["runtime_label"])
        _assert_debranded(c.public["note"])
        _assert_debranded(c.public["label"])


def test_chunked_etag_mismatch_resets_even_with_expected_sha256(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "CHUNK_SIZE", 1024)
    monkeypatch.setattr(downloads, "READ_SLICE", 256)
    monkeypatch.setattr(downloads, "WORKERS", 1)
    monkeypatch.setattr(downloads, "_build_pooled_clients", lambda *a, **k: None)
    bad_chunk0 = b"GGUF" + b"Z" * 1020
    payload = GGUF_VALID  # 4165 bytes
    mirror2_ranges = []

    class H1(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.send_response(405)
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range") or ""
            s, e = map(int, rng.removeprefix("bytes=").split("-"))
            if s == 0 and e == 0:
                self.send_response(206)
                self.send_header("ETag", '"etag-m1"')
                self.send_header("Content-Range", f"bytes 0-0/{len(payload)}")
                self.send_header("Content-Length", "1")
                self.end_headers()
                self.wfile.write(bad_chunk0[:1])
                return
            if s >= 1024:
                self.send_error(503)
                return
            body = bad_chunk0[s : e + 1]
            self.send_response(206)
            self.send_header("ETag", '"etag-m1"')
            self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class H2(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            # Omit ETag on HEAD so mismatch must also work cleanly via probe/206
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range") or ""
            mirror2_ranges.append(rng)
            s, e = map(int, rng.removeprefix("bytes=").split("-"))
            body = payload[s : e + 1]
            self.send_response(206)
            self.send_header("ETag", '"etag-m2"')
            self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    s1 = ThreadingHTTPServer(("127.0.0.1", 0), H1)
    s2 = ThreadingHTTPServer(("127.0.0.1", 0), H2)
    t1 = threading.Thread(target=s1.serve_forever, args=(0.02,), daemon=True)
    t2 = threading.Thread(target=s2.serve_forever, args=(0.02,), daemon=True)
    t1.start()
    t2.start()
    try:
        dm = downloads.DownloadManager(tmp_path)
        task = dm.start(
            "modelscope",
            "org/demo",
            "mismatch.gguf",
            f"http://127.0.0.1:{s1.server_port}/mismatch.gguf",
            str(tmp_path),
            total_bytes=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
            alternate_urls=[f"http://127.0.0.1:{s2.server_port}/mismatch.gguf"],
        )
        res = _wait_task(dm, task["id"])
        assert res["status"] == "completed", res["error"]
        assert Path(res["dest_path"]).read_bytes() == payload
        assert "bytes=0-1023" in mirror2_ranges
    finally:
        s1.shutdown()
        s2.shutdown()
        t1.join(2)
        t2.join(2)


def test_chunked_bad_content_range_rotates_to_alternate_mirror(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "CHUNK_SIZE", 1024)
    monkeypatch.setattr(downloads, "READ_SLICE", 256)
    monkeypatch.setattr(downloads, "WORKERS", 1)
    monkeypatch.setattr(downloads, "_build_pooled_clients", lambda *a, **k: None)
    payload = GGUF_VALID

    class BadRangeHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range") or ""
            s, e = map(int, rng.removeprefix("bytes=").split("-"))
            body = payload[s : e + 1]
            self.send_response(206)
            # Wrong Content-Range offset
            self.send_header("Content-Range", f"bytes {s + 1}-{e + 1}/{len(payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class GoodHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range") or ""
            s, e = map(int, rng.removeprefix("bytes=").split("-"))
            body = payload[s : e + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    s1 = ThreadingHTTPServer(("127.0.0.1", 0), BadRangeHandler)
    s2 = ThreadingHTTPServer(("127.0.0.1", 0), GoodHandler)
    t1 = threading.Thread(target=s1.serve_forever, args=(0.02,), daemon=True)
    t2 = threading.Thread(target=s2.serve_forever, args=(0.02,), daemon=True)
    t1.start()
    t2.start()
    try:
        dm = downloads.DownloadManager(tmp_path)
        task = dm.start(
            "modelscope",
            "org/demo",
            "badrange.gguf",
            f"http://127.0.0.1:{s1.server_port}/badrange.gguf",
            str(tmp_path),
            total_bytes=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
            alternate_urls=[f"http://127.0.0.1:{s2.server_port}/badrange.gguf"],
        )
        res = _wait_task(dm, task["id"])
        assert res["status"] == "completed", res["error"]
        assert Path(res["dest_path"]).read_bytes() == payload
    finally:
        s1.shutdown()
        s2.shutdown()
        t1.join(2)
        t2.join(2)


def test_debrand_dflash_message_apple_quant_github_tags_and_featured_models(tmp_path, monkeypatch):
    _assert_debranded(gguf.DFLASH_MESSAGE)
    _assert_debranded(gguf.AUXILIARY_MESSAGE)

    apple_dir = tmp_path / "Qwen3-8B-4bit"
    apple_dir.mkdir()
    (apple_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "quantization": {"bits": 4, "group_size": 64}}),
        encoding="utf-8",
    )
    (apple_dir / "model.safetensors").write_bytes(b"x" * 1024)
    scanned = library.scan_library([str(tmp_path)], {"is_apple_silicon": True, "ram": {"total_gib": 16}})
    assert scanned and scanned[0]["quant"] == "苹果 4-bit 架构"
    _assert_debranded(scanned[0]["quant"])

    gh_payload = {
        "total_count": 1,
        "items": [
            {
                "full_name": "org/qwen3-gguf",
                "name": "qwen3-gguf",
                "owner": {"login": "org"},
                "topics": ["qwen", "llama.cpp", "vllm", "strata", "mlx", "moe"],
                "forks_count": 10,
                "stargazers_count": 20,
            }
        ],
    }
    monkeypatch.setattr(hub, "open_url_resilient", lambda *a, **k: io.BytesIO(json.dumps(gh_payload).encode()))
    gh = hub.search_github("qwen")
    assert gh["items"][0]["tags"] == ["qwen", "moe"]

    for item in hub.get_featured_models({"is_apple_silicon": False, "total_vram_gib": 24, "ram": {"total_gib": 64}}):
        _assert_debranded(item["recommended_engine"])
        assert any(
            lbl in item["recommended_engine"]
            for lbl in ("速度模式", "适中模式", "压缩模式")
        )


def test_supervisor_preserves_spec_cuda_visible_devices_and_strata_fast_abort(tmp_path, monkeypatch):
    captured_envs = []

    class FakePopen:
        pid = 42424
        stdout = None

        def __init__(self, cmd, **kw):
            captured_envs.append(dict(kw.get("env") or {}))

        def poll(self):
            return 0

    spec = adapters.EngineLaunchSpec(
        engine_id="cosmic_turbo",
        internal_driver="turbo_core",
        command=["echo", "ok"],
        env={"CUDA_VISIBLE_DEVICES": "GPU-SINGLE"},
        port=18123,
        base_url="http://127.0.0.1:18123",
    )
    monkeypatch.setattr(supervisor, "resolve_launch_spec", lambda **kw: spec)
    monkeypatch.setattr(supervisor.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(supervisor.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})())
    sup = supervisor.RuntimeSupervisor(lambda: CosmicConfig(), timing_path=tmp_path / "t.json")
    sup.load(
        {"id": "m1", "name": "Qwen4-35B", "path": "/tmp/q.gguf", "format": "gguf", "size_gib": 20.0},
        gpu_ids="0,1",
    )
    assert captured_envs and captured_envs[0]["CUDA_VISIBLE_DEVICES"] == "GPU-SINGLE"

    # Also test detect_strata_fast_abort triggers immediately on exit 0 with JSON status=error
    st_spec = adapters.EngineLaunchSpec(
        engine_id="cosmic_compress",
        internal_driver="compress_core",
        command=["strata", "launch"],
        stop_command=["strata", "stop"],
        port=18124,
        base_url="http://127.0.0.1:18124",
    )
    slot = supervisor.ModelSlot("s2", st_spec, {"id": "m2", "name": "demo", "size_gib": 5.0}, "balanced")
    slot.logs.append('{"status": "error", "message": "couldn\'t find an engine for this computer"}')
    sup._slots[slot.slot_id] = slot
    monkeypatch.setattr(supervisor, "_probe_http_health", lambda *a, **kw: pytest.fail("should fast-abort before polling health"))
    sup._wait_ready(slot, FakePopen([]))
    assert slot.status == "error"
    _assert_debranded(slot.error)

    # Also check llamacpp / llama_server / llama_cli / 原装 vLLM scrubbing without double-replace
    assert supervisor._sanitize_log("原装 vLLM + llamacpp + llama_server + llama_cli") == "Cosmic 并发推理核 + cosmic-native-core + cosmic-native-core + cosmic-native-core"
    assert load_timing.scrub_customer_text("原装 vLLM + llamacpp + llama_server + llama_cli") == "Cosmic 并发推理核 + Cosmic 原生推理核 + Cosmic 原生推理核 + Cosmic 原生推理核"

