"""Regression: a real GGUF header and a Q4_K_M label do not make DFlash a main model."""
import hashlib
import io
import json
import os
import struct
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from cosmicvllm import downloads, gguf, hub, library
from cosmicvllm.api import create_app
from cosmicvllm.supervisor import RuntimeSupervisor


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def metadata(architecture, *, name="", version=3):
    fields = [string("general.architecture") + struct.pack("<I", 8) + string(architecture)]
    if name:
        fields.insert(0, string("general.name") + struct.pack("<I", 8) + string(name))
    return struct.pack("<4sIQQ", b"GGUF", version, 81, len(fields)) + b"".join(fields)


DRAFT = metadata("dflash")
MAIN = metadata("qwen4exp", name="supports DFlash")
TABLE = (struct.pack("<4sIQQ", b"GGUF", 3, 1, 2) + string("split.no") + struct.pack("<IH", 2, 1)
         + string("split.count") + struct.pack("<IH", 2, 2))
PUBLIC_NAME = "dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
HIDDEN = "Qwen4-35B-A3B-UD-Q4_K_M.gguf"
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
SOURCE = "https://example.invalid/models/"


@pytest.mark.parametrize("version", [2, 3])
def test_structured_detection_not_a_substring_or_size_threshold(tmp_path, version):
    path = tmp_path / "main.gguf"
    for payload, expected in [
        (MAIN, False), (TABLE, False), (metadata("DFlash", name="renamed", version=version), True),
        (metadata("dflash2", version=version), True), (DRAFT[:30], False),
        (metadata("qwen4exp", version=version) + DRAFT, False),
    ]:
        path.write_bytes(payload)
        assert gguf.has_dflash_prefix(payload) is expected
        assert gguf.has_dflash_header(path, fresh=True) is expected


def test_draft_cannot_be_imported_from_cache_explicit_path_or_ollama(tmp_path):
    path = tmp_path / HIDDEN
    path.write_bytes(DRAFT)
    manifests = tmp_path / "manifests" / "example"
    manifests.mkdir(parents=True)
    (manifests / "latest").write_text(json.dumps({
        "layers": [{"digest": "sha256:demo", "mediaType": "application/vnd.ollama.image.model"}],
    }))
    (tmp_path / "blobs").mkdir()
    blob = tmp_path / "blobs" / "sha256-demo"
    blob.write_bytes(DRAFT)
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"extra_paths": [str(path)], "models": [{"path": str(blob)}]}))
    assert not library.scan_library([str(tmp_path)], {})
    assert not library.scan_library_with_index(
        [str(tmp_path)], {}, [], index_path=index, include_standard_caches=False,
    )["models"]
    assert path.read_bytes() == blob.read_bytes() == DRAFT


def test_real_split_member_is_kept_and_replaced_sidecar_rejected_at_launch(tmp_path):
    first = tmp_path / "model-00001-of-00002.gguf"
    last = tmp_path / "model-00002-of-00002.gguf"
    first.write_bytes(MAIN)
    last.write_bytes(TABLE)
    model, = library.scan_library([str(tmp_path)], {})
    assert model["complete_shards"] and model["size_bytes"] == len(MAIN + TABLE)
    library.check_model_launch(model)
    last.write_bytes(DRAFT)
    assert not any(m["complete_shards"] for m in library.scan_library([str(tmp_path)], {}))
    with pytest.raises(ValueError, match="辅助") as exc_rt:
        RuntimeSupervisor(lambda: {}, timing_path=tmp_path / "time.json").load(model, keep_existing=True)
    assert "dflash" not in str(exc_rt.value).lower()
    assert first.read_bytes() == MAIN and last.read_bytes() == DRAFT


def test_launch_rechecks_unchanged_name_length_and_mtime(tmp_path):
    path = tmp_path / HIDDEN
    path.write_bytes(metadata("qwen35"))
    old = path.stat()
    model, = library.scan_library([str(tmp_path)], {})
    path.write_bytes(DRAFT)
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert path.stat().st_size == old.st_size
    with pytest.raises(ValueError, match="辅助") as exc_chk:
        library.check_model_launch(model)
    assert "dflash" not in str(exc_chk.value).lower()


@pytest.mark.parametrize("name,url", [
    (PUBLIC_NAME, SOURCE + "source"),
    ("MTP/aux.gguf", SOURCE + "source"),
    (HIDDEN, SOURCE + "MTP%2Fdflash%2DQwen4.gguf?download=true"),
])
def test_reject_direct_auxiliary_before_creating_directory(tmp_path, name, url):
    manager = downloads.DownloadManager(tmp_path)
    with pytest.raises(downloads.AuxiliaryWeightError):
        manager.start("modelscope", REPO, name, url, str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_ista_shared_table_alias_is_not_classified_as_a_draft():
    name = "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00002-of-00002.gguf"
    assert not downloads._auxiliary_source(name, SOURCE + "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf")
    assert not hub.is_gguf_sidecar(name)


class Response(io.BytesIO):
    def __init__(self, body, request):
        interval = request.get_header("Range")
        self.status = 206 if interval else 200
        self.headers = {"Content-Length": str(len(body))}
        if interval:
            a, b = map(int, interval.split("=")[1].split("-"))
            self.headers["Content-Range"] = f"bytes {a}-{b}/{len(body)}"
            body = body[a:b+1]
        super().__init__(body)

    def getcode(self):
        return self.status


@pytest.mark.parametrize("chunk,slice_size,filename", [
    (4096, 1024, HIDDEN), (256, 128, HIDDEN), (256, 32, HIDDEN), (4096, 32, "renamed.bin"),
])
def test_renamed_download_never_published_or_retried(tmp_path, monkeypatch, chunk, slice_size, filename):
    body = DRAFT + bytes(1024)
    monkeypatch.setattr(downloads, "CHUNK_SIZE", chunk)
    monkeypatch.setattr(downloads, "READ_SLICE", slice_size)
    dest = tmp_path / "repo" / filename
    dest.parent.mkdir()
    dest.write_bytes(MAIN)
    manager = downloads.DownloadManager(tmp_path, lambda: pytest.fail("unexpected completion"))
    with patch.object(downloads, "open_url_resilient", side_effect=lambda req, **kw: Response(body, req)) as wire:
        task = manager.start("modelscope", "org/repo", filename, SOURCE + "source", str(tmp_path),
                             len(body), hashlib.sha256(body).hexdigest())
        limit = time.monotonic() + 3
        while time.monotonic() < limit and manager.list_tasks()[0]["status"] != "failed":
            time.sleep(0.005)
        result = manager.list_tasks()[0]
        assert result["status"] == "failed" and "辅助" in result["blocked_reason"] and "dflash" not in result["blocked_reason"].lower()
        assert dest.read_bytes() == MAIN
        n = wire.call_count
        assert n > 0
        for dm in (manager, downloads.DownloadManager(tmp_path)):
            with pytest.raises(downloads.AuxiliaryWeightError, match="辅助"):
                dm.retry(task["id"])
        assert wire.call_count == n


@pytest.mark.parametrize("status,name", [("completed", HIDDEN), ("paused", HIDDEN), ("failed", PUBLIC_NAME)])
def test_historical_task_retained_but_api_retry_and_direct_source_declined(tmp_path, status, name):
    dest = tmp_path / name
    original = dest if status == "completed" else Path(str(dest) + ".part")
    original.write_bytes(DRAFT)
    legacy = dict(id="old", source="modelscope", repo_id=REPO, url=SOURCE + "source", filename=name,
                  dest_path=str(dest), status=status)
    (tmp_path / "downloads.json").write_text(json.dumps([legacy]))
    (tmp_path / "config.json").write_text(json.dumps({"api_keys": [], "api_key": "",
                                                       "cosmic_account": {"logged_in": True}}))
    with patch("cosmicvllm.api.get_hardware_snapshot", return_value={}):
        client = TestClient(create_app(data_dir=tmp_path), client=("127.0.0.1", 50980))
        try:
            old, = client.get("/api/downloads").json()["tasks"]
            assert old["status"] == status and "辅助" in old["blocked_reason"] and "dflash" not in old["blocked_reason"].lower()
            retry = client.post("/api/downloads/old/retry")
            direct = client.post("/api/downloads", json=dict(source="modelscope", repo_id=REPO, filename=PUBLIC_NAME,
                                                              url=SOURCE + "source", dest_dir=str(tmp_path)))
            assert retry.status_code == direct.status_code == 409
            assert "辅助" in retry.json()["detail"] and "dflash" not in retry.json()["detail"].lower()
        finally:
            client.close()
    assert original.read_bytes() == DRAFT
