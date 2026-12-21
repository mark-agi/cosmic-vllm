"""Synthetic, bounded HTTP fixtures for model selection and verified publication."""
import hashlib
import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from cosmicvllm import downloads, hub, library
from cosmicvllm.calculator import estimate_hardware_performance

REPO = "unsloth/Qwen3.6-35B-A3B-GGUF"
FILENAME = "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
SIZE = 22_360_456_160
IMATRIX_SIZE = 192_223_904
HW = {"total_vram_gib": 32, "ram": {"total_gib": 64}}
GGUF = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + bytes(range(256)) * 16


def weight(path, size=SIZE):
    return {"name": path.split("/")[-1], "path": path, "format": "gguf", "size_bytes": size}


def test_qwen_matches_both_current_public_file_trees():
    featured = next(item for item in hub.get_featured_models(HW) if item["id"] == REPO)
    assert featured["recommended_file"] == FILENAME
    assert featured["size_bytes"] == SIZE
    row = next(r for r in estimate_hardware_performance()["models"] if r["id"] == "m-35b-moe")
    assert row["size_gib"] == round(SIZE / 2**30, 2)


@pytest.mark.parametrize("sidecar", ["mtp-" + FILENAME, "mmproj-F16.gguf", "imatrix_unsloth.gguf_file",
                                      "draft-Qwen3.6-35B-A3B.gguf"])
def test_never_select_auxiliary_weights_even_when_alone_or_requested(sidecar):
    small = weight(sidecar, IMATRIX_SIZE)
    main = weight(FILENAME)
    assert hub.pick_recommended_file([small, main], HW, FILENAME) == [main]
    assert not hub.pick_recommended_file([small], HW)
    assert not hub.pick_recommended_file([small, main], HW, sidecar)


def test_recommendation_rejects_undersize_and_ambiguous_payloads():
    assert not hub.pick_recommended_file([weight(FILENAME, IMATRIX_SIZE)], HW, FILENAME)
    assert not hub.pick_recommended_file([weight("a/" + FILENAME), weight("b/" + FILENAME)], HW, FILENAME)


def test_scan_excludes_auxiliaries_inconsistent_shards_and_stale_truncation(tmp_path):
    for name in ("imatrix-Q4.gguf", "draft-Q4.gguf", "mmproj-Q4.gguf", "mtp-test.gguf",
                 "bad-00001-of-00002.gguf", "bad-00002-of-00003.gguf", "main.gguf"):
        (tmp_path / name).write_bytes(GGUF)
    old = tmp_path / FILENAME
    old.write_bytes(GGUF)
    history = [{"dest_path": str(old), "filename": FILENAME, "status": "completed", "total_bytes": SIZE}]
    rows = library.scan_library([str(tmp_path)], HW, history)
    assert [r["name"] for r in rows if r["complete_shards"]] == ["main"]


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(downloads, "CHUNK_SIZE", 1024)
    monkeypatch.setattr(downloads, "READ_SLICE", 192)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.send_error(405)

        def do_GET(self):
            body = GGUF
            header = self.headers.get("Range")
            content_range = None
            if self.path == "/tiny":
                body = GGUF[:192]
            elif self.path == "/html":
                body = b"<html>" + b"x" * (len(GGUF) - 6)
            elif self.path == "/unknown":
                body = GGUF[:192]
            elif self.path in ("/ranges", "/wrong-range") and header:
                start, end = map(int, header.removeprefix("bytes=").split("-"))
                body = GGUF[start:end + 1]
                if self.path == "/wrong-range":
                    start += 1
                    end += 1
                content_range = f"bytes {start}-{end}/{len(GGUF)}"
            self.send_response(206 if content_range else 200)
            if content_range:
                self.send_header("Content-Range", content_range)
            if self.path != "/unknown":
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        worker = threading.Thread(target=http.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}"
        finally:
            http.shutdown()
            worker.join(2)


def finished(manager):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        task = manager.list_tasks()[0]
        if task["status"] in ("completed", "failed", "cancelled"):
            return task
        time.sleep(0.01)
    pytest.fail(f"download did not terminate: {task!r}")


@pytest.mark.parametrize("endpoint,size,sha", [
    ("tiny", 512, ""), ("tiny", len(GGUF), ""), ("wrong-range", len(GGUF), ""),
    ("html", len(GGUF), ""), ("unknown", 0, ""), ("ranges", len(GGUF), "0" * 64),
])
def test_rejected_download_never_replaces_existing_model(server, tmp_path, endpoint, size, sha):
    dest = tmp_path / "demo" / "model.gguf"
    dest.parent.mkdir()
    dest.write_bytes(b"original")
    completed = []
    manager = downloads.DownloadManager(tmp_path, on_complete=lambda: completed.append(True))
    manager.start("modelscope", "org/demo", "model.gguf", f"{server}/{endpoint}", str(tmp_path), size, sha)
    result = finished(manager)
    assert result["status"] == "failed"
    assert result["error"] and not completed
    assert dest.read_bytes() == b"original"
    assert not Path(str(dest) + ".state.json").exists()


@pytest.mark.parametrize("endpoint", ["ranges", "no-range"])
def test_complete_model_can_be_published_with_or_without_ranges(server, tmp_path, endpoint):
    manager = downloads.DownloadManager(tmp_path)
    manager.start("modelscope", "org/demo", "model.gguf", f"{server}/{endpoint}", str(tmp_path),
                  len(GGUF), hashlib.sha256(GGUF).hexdigest())
    result = finished(manager)
    assert result["status"] == "completed", result["error"]
    assert Path(result["dest_path"]).read_bytes() == GGUF
    assert result["downloaded_bytes"] == result["total_bytes"] == len(GGUF)


def test_failed_checksum_retries_from_network_instead_of_bad_resume_bitmap(server, tmp_path):
    manager = downloads.DownloadManager(tmp_path)
    dest = tmp_path / "demo" / "model.gguf"
    dest.parent.mkdir()
    Path(str(dest) + ".part").write_bytes(b"x" * len(GGUF))
    Path(str(dest) + ".state.json").write_text(json.dumps({
        "total": len(GGUF), "chunk_size": 1024, "done": [0, 1, 2, 3, 4],
    }))
    manager.start("modelscope", "org/demo", "model.gguf", f"{server}/ranges", str(tmp_path),
                  len(GGUF), hashlib.sha256(GGUF).hexdigest())
    failed = finished(manager)
    assert failed["status"] == "failed" and not dest.exists()
    manager.retry(failed["id"])
    assert finished(manager)["status"] == "completed"
    assert dest.read_bytes() == GGUF


@pytest.mark.parametrize("sidecar", ["MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
                                      "dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
                                      "MTP/aux-Q4_K_M.gguf"])
def test_qwen4_download_uses_full_variant_instead_of_240mb_draft(sidecar, tmp_path):
    aux = weight(sidecar, 240_357_440)
    name = "Qwen4-35B-A3B-UD-Q4_K_M"
    main = [
        weight(f"UD-Q4_K_M/{name}-00001-of-00002.gguf", 23_664_328_800),
        weight(f"UD-Q4_K_M/{name}-00002-of-00002.gguf", 11_520_258_240),
    ]
    assert hub.pick_recommended_file([aux, *main[::-1]], HW) == main
    assert not hub.pick_recommended_file([aux, *main], HW, sidecar)
    assert not hub.pick_recommended_file([aux, main[0]], HW)
    (tmp_path / sidecar).parent.mkdir(exist_ok=True)
    (tmp_path / sidecar).write_bytes(GGUF)
    assert not library.scan_library([str(tmp_path)], HW, [])


def test_preferred_family_with_split_files_only():
    name = "Qwen4-35B-A3B-UD-Q4_K_M"
    main = [weight(f"UD-Q4_K_M/{name}-{i:05}-of-00002.gguf") for i in [1, 2]]
    other = weight("another-Q4_K_M.gguf")
    assert hub.pick_recommended_file([other, *main], HW, name + ".gguf") == main
    assert not hub.pick_recommended_file([other, main[0]], HW, name + ".gguf")


def test_index_cannot_resurrect_missing_shards_or_truncated_downloads(tmp_path):
    index = tmp_path / "index.json"
    first = tmp_path / "model-00001-of-00002.gguf"
    second = tmp_path / "model-00002-of-00002.gguf"
    old = tmp_path / "stale.gguf"
    old.write_bytes(GGUF)
    second.write_bytes(GGUF)
    index.write_text(json.dumps({"extra_paths": [str(second)], "models": [{"path": str(old)}]}))
    history = [{"dest_path": str(old), "status": "completed", "total_bytes": SIZE}]

    def scan():
        return library.scan_library_with_index([], HW, history, index_path=index, include_standard_caches=False)["models"]

    assert not any(x["complete_shards"] for x in scan())
    first.write_bytes(GGUF)
    models = scan()
    assert len(models) == 1
    assert models[0]["path"] == str(first) and models[0]["shards"] == 2
    assert models[0]["size_bytes"] == 2 * len(GGUF)


def test_no_checksum_does_not_accept_other_sources_saved_chunks(server, tmp_path):
    manager = downloads.DownloadManager(tmp_path)
    dest = tmp_path / "demo" / "model.gguf"
    dest.parent.mkdir()
    Path(str(dest) + ".part").write_bytes(GGUF[:24] + b"x" * (len(GGUF) - 24))
    Path(str(dest) + ".state.json").write_text(json.dumps({
        "total": len(GGUF), "chunk_size": 1024, "done": [0, 1, 2, 3, 4],
        "source_id": "from-another-url",
    }))
    manager.start("modelscope", "org/demo", "model.gguf", f"{server}/ranges", str(tmp_path), len(GGUF))
    assert finished(manager)["status"] == "completed"
    assert dest.read_bytes() == GGUF


ISTA = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
ISTA_FIRST = "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"
ISTA_SECOND = ISTA_FIRST.replace("-00001-", "-00002-")
NGRAM = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
NGRAM_SHA = "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"


@pytest.mark.parametrize("source", ["modelscope", "huggingface"])
def test_ista_reuses_the_published_ngram_only_for_its_matching_build(monkeypatch, source):
    import io

    rows = [
        (ISTA_FIRST, 20_924_383_520, "1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374"),
        (NGRAM, 21_760_487_616, NGRAM_SHA),
        ("ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 40_960_917_696, "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"),
    ]

    def listing(repo):
        if source == "modelscope":
            data = {"Data": {"Files": [dict(Type="blob", Path=p, Size=s, Sha256=h) for p, s, h in rows]}}
            monkeypatch.setattr(hub, "open_url_resilient", lambda *a, **k: io.BytesIO(json.dumps(data).encode()))
            return hub.list_modelscope_files(repo, HW)["files"]
        data = [dict(type="file", path=p, size=s, lfs={"oid": h}) for p, s, h in rows]
        monkeypatch.setattr(hub, "_hf_fetch_json_parallel", lambda *a, **k: (data, "https://huggingface.co"))
        return hub.list_huggingface_files(repo, HW)["files"]

    files = listing(ISTA)
    assert [f["name"] for f in files] == [ISTA_FIRST, ISTA_SECOND]
    assert files[1]["download_url"].endswith("/" + NGRAM)
    assert files[1]["sha256"] == NGRAM_SHA
    for pref in ("", ISTA_FIRST, ISTA_SECOND):
        assert hub.pick_recommended_file(files, HW, pref) == files
    assert not hub.pick_recommended_file(listing("different/model"), HW)
    rows[1] = (NGRAM, 21_760_487_616, "0" * 64)
    assert not hub.pick_recommended_file(listing(ISTA), HW)


def test_verified_first_shard_is_not_downloaded_again(monkeypatch, tmp_path):
    def refuse_network(*a, **k):
        raise ValueError("Expected reuse, no network allowed")

    monkeypatch.setattr(downloads, "open_url_resilient", refuse_network)
    dest = tmp_path / ISTA.split("/")[-1] / ISTA_FIRST
    dest.parent.mkdir()
    dest.write_bytes(GGUF)
    manager = downloads.DownloadManager(tmp_path)
    manager.start("modelscope", ISTA, ISTA_FIRST, "https://example.invalid/part1", str(tmp_path),
                  len(GGUF), hashlib.sha256(GGUF).hexdigest())
    assert finished(manager)["status"] == "completed"
    assert dest.read_bytes() == GGUF
    assert not Path(str(dest) + ".part").exists()
    manager.start("modelscope", ISTA, ISTA_FIRST, "https://example.invalid/part1", str(tmp_path),
                  len(GGUF), "0" * 64)
    assert finished(manager)["status"] == "failed"
    assert dest.read_bytes() == GGUF
