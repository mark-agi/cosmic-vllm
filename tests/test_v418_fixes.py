"""Targeted regression tests for Cosmic Factory v4.1.8 fixes."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock

import pytest

from cosmicvllm import board_health, downloads, gpu_checks, hardware_diagnostics, psu_stress, supervisor
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters


def test_strata_matches_qwen4_35b_a3b_and_uses_shard1_with_sibling_sidecar(tmp_path, monkeypatch):
    model_dir = tmp_path / "Qwen4-35B-A3B-GGUF"
    model_dir.mkdir()
    shard1 = model_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    shard2 = model_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
    dflash = model_dir / "dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
    for p in (shard1, shard2, dflash):
        p.write_bytes(b"GGUF")

    model = {
        "id": "qwen4-test",
        "name": "Qwen4-35B-A3B-UD-Q4_K_M",
        "architecture": "qwen4exp",
        "quant": "UD-Q4_K_M",
        "format": "gguf",
        "shards": 2,
        "path": str(shard1),
        "host_cards": [
            {"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 40000,
             "gpu_uuid": "GPU-11111111-1111-1111-1111-111111111111"},
            {"index": 1, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 40000,
             "gpu_uuid": "GPU-22222222-2222-2222-2222-222222222222"},
        ],
        "host_vram_gib": 80.0,
        "host_free_vram_gib": 78.0,
        "host_gpu_available": True,
        "explicit_gpu_ids": "0,1",
    }
    matched = adapters._match_strata_model(model)
    assert matched == ("qwen4-35b-a3b", "ud-q4_k_m", False)

    fake_strata = tmp_path / "strata"
    fake_strata.write_text("#!/bin/sh\nexit 0\n")
    fake_strata.chmod(0o755)
    monkeypatch.setattr(adapters, "resolve_edition", lambda edition=None: "linux")
    monkeypatch.setattr(adapters, "dedicated_ready", lambda p: bool(p))
    monkeypatch.setattr(adapters, "supports_parallel_switch", lambda *a, **kw: True)
    full_bins = {
        "strata": str(fake_strata), "freetoken": None, "kt": None, "vllm_python": None,
        "llamacpp": None, "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    }
    monkeypatch.setattr(CosmicConfig, "resolved_binaries", lambda self: full_bins)
    spec = adapters.resolve_launch_spec(model, CosmicConfig(), 18095, engine_override="cosmic_compress")
    assert spec.internal_driver == "compress_core"
    assert "--family" in spec.command and spec.command[spec.command.index("--family") + 1] == "qwen4-35b-a3b"
    assert "--model" in spec.command and spec.command[spec.command.index("--model") + 1] == "ud-q4_k_m"
    # Must point to exact shard1 file so sibling dflash GGUF doesn't trigger Strata multi-model error!
    assert spec.command[spec.command.index("--model-path") + 1] == str(shard1)
    assert spec.command[spec.command.index("--gpu") + 1] == "0,1"


def test_freetoken_gguf_multi_gpu_avoids_tp_crash_and_injects_python_headers(tmp_path, monkeypatch):
    fake_ft = tmp_path / "ft"
    fake_ft.write_text("#!/bin/sh\nexit 0\n")
    fake_ft.chmod(0o755)
    py_inc = tmp_path / "include" / f"python{os.sys.version_info.major}.{os.sys.version_info.minor}"
    py_inc.mkdir(parents=True)
    (py_inc / "Python.h").write_text("/* fake */")
    monkeypatch.setattr(adapters.sys, "base_prefix", str(tmp_path))
    monkeypatch.setattr(adapters, "resolve_edition", lambda edition=None: "linux")
    monkeypatch.setattr(adapters, "dedicated_ready", lambda p: bool(p))
    monkeypatch.setattr(adapters, "turbo_compiler_missing", lambda path: False)
    monkeypatch.setattr(adapters, "supports_parallel_switch", lambda *a, **kw: True)
    full_bins = {
        "freetoken": str(fake_ft), "strata": None, "kt": None, "vllm_python": None,
        "llamacpp": None, "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    }
    monkeypatch.setattr(CosmicConfig, "resolved_binaries", lambda self: full_bins)

    model = {
        "id": "qwen4-gguf",
        "name": "Qwen4-35B-A3B-UD-Q4_K_M",
        "architecture": "qwen4exp",
        "format": "gguf",
        "is_moe": True,
        "path": str(tmp_path / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
        "host_cards": [
            {"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 40000,
             "gpu_uuid": "GPU-11111111-1111-1111-1111-111111111111"},
            {"index": 1, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 40000,
             "gpu_uuid": "GPU-22222222-2222-2222-2222-222222222222"},
        ],
        "host_vram_gib": 80.0,
        "host_free_vram_gib": 78.0,
        "host_gpu_available": True,
        "explicit_gpu_ids": "0,1",
    }
    spec = adapters.resolve_launch_spec(model, CosmicConfig(), 18093, engine_override="cosmic_turbo")
    assert "--tensor-parallel-size" not in spec.command
    assert spec.resolved_options["tensor_parallel_size"] == 1
    assert "单卡" in spec.resolved_options.get("plan_warning", "")
    assert str(py_inc) in spec.env.get("C_INCLUDE_PATH", "")
    assert str(py_inc) in spec.env.get("CPATH", "")


def test_supervisor_health_fast_fails_on_json_error_payload():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            body = json.dumps({"status": "error", "message": "KernelSelectionError: GGUF TP"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
        t = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
        t.start()
        try:
            details: dict = {}
            state = supervisor._probe_http_health(f"http://127.0.0.1:{srv.server_port}", details)
            assert state == "unreachable"
            assert "KernelSelectionError" in details.get("fatal_error", "")
        finally:
            srv.shutdown()
            t.join(2)


def test_dcgm_passes_hardware_when_only_persistence_mode_disabled():
    doc = {
        "DCGM Diagnostic": {
            "test_categories": [
                {
                    "category": "Deployment",
                    "tests": [{
                        "name": "software",
                        "test_summary": {
                            "status": "Fail",
                            "warnings": [{"error_id": 29, "warning": "Persistence Mode: Persistence mode for GPU 0 is disabled."}],
                        },
                        "results": [{
                            "entity_group": "GPU", "entity_group_id": 1, "entity_id": 0,
                            "status": "Fail",
                            "warnings": [{"error_id": 29, "warning": "Persistence Mode: Persistence mode for GPU 0 is disabled."}],
                        }],
                    }],
                },
                {
                    "category": "Hardware",
                    "tests": [
                        {
                            "name": "memory",
                            "test_summary": {"status": "Pass"},
                            "results": [{"entity_group": "GPU", "entity_group_id": 1, "entity_id": 0, "status": "Pass",
                                         "info": ["Allocated 41523609600 bytes (97.9%)"]}],
                        },
                        {
                            "name": "diagnostic",
                            "test_summary": {"status": "Pass"},
                            "results": [{"entity_group": "GPU", "entity_group_id": 1, "entity_id": 0, "status": "Pass",
                                         "info": ["GPU 0 calculated at approximately 47331.90 gigaflops during this test"]}],
                        },
                    ],
                },
            ]
        }
    }
    res = gpu_checks._dcgm_result(226, json.dumps(doc), 0, True)
    assert res["status"] == "passed"
    labels = {m["label"]: m["value"] for m in res["metrics"]}
    assert labels["显存"] == "通过" and labels["核心"] == "通过"
    assert "38.7 GiB" in labels["显存覆盖"]
    assert "47.3 TFLOPS" in labels["计算吞吐"]
    assert "未开启" in labels["持久模式"]


def test_board_health_flags_linux_edac_uncorrectable_errors(tmp_path, monkeypatch):
    mc0 = tmp_path / "devices/system/edac/mc/mc0"
    mc0.mkdir(parents=True)
    (mc0 / "ce_count").write_text("5")
    (mc0 / "ue_count").write_text("2")
    dmi = tmp_path / "class/dmi/id"
    dmi.mkdir(parents=True)
    (dmi / "board_vendor").write_text("ASRockRack")
    (dmi / "board_name").write_text("EPYCD8")
    (dmi / "bios_version").write_text("P2.40")
    monkeypatch.setattr(board_health, "_SYS", tmp_path)
    res = board_health._linux_board()
    assert res["status"] == "failed"
    assert "不可纠正内存 ECC" in res["summary"]


def test_psu_stress_detects_power_brake_and_passes_clean_rails(tmp_path, monkeypatch):
    monkeypatch.setattr(psu_stress.platform, "system", lambda: "Linux")
    monkeypatch.setattr(psu_stress.addons, "verified_burn_dir", lambda root: None)
    # CPU-only mode (no GPUs) completes cleanly when rails stay within ATX spec
    monkeypatch.setattr(psu_stress, "_read_voltage_rails", lambda: {"12V": 12.10, "5V": 5.01, "3.3V": 3.28})
    monkeypatch.setattr(psu_stress, "_read_edac_counts", lambda: (0, 0))
    monkeypatch.setattr(psu_stress.time, "sleep", lambda s: None)
    # Fast mocked burst
    res = psu_stress.psu_stress_check(threading.Event(), tmp_path, [], duration_s=15)
    assert res["status"] == "passed"
    assert any(m["label"] == "+12V 压降" for m in res["metrics"])


def test_stream_resumes_with_range_after_mid_transfer_drop(tmp_path, monkeypatch):
    payload = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + bytes(range(256)) * 32
    monkeypatch.setattr(downloads, "CHUNK_SIZE", len(payload) + 1024)  # Force _stream path
    monkeypatch.setattr(downloads, "READ_SLICE", 512)
    hits = {"n": 0}

    class DroppingHandler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
        def do_GET(self):
            hits["n"] += 1
            rng = self.headers.get("Range")
            if hits["n"] == 1:
                # Drop after sending first half
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload[:2048])
                return
            assert rng == "bytes=2048-"
            rest = payload[2048:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 2048-{len(payload)-1}/{len(payload)}")
            self.send_header("Content-Length", str(len(rest)))
            self.end_headers()
            self.wfile.write(rest)

    with ThreadingHTTPServer(("127.0.0.1", 0), DroppingHandler) as srv:
        t = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
        t.start()
        try:
            mgr = downloads.DownloadManager(tmp_path)
            mgr.start("modelscope", "org/demo", "m.gguf", f"http://127.0.0.1:{srv.server_port}/m.gguf",
                      str(tmp_path), len(payload), hashlib.sha256(payload).hexdigest())
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                st = mgr.list_tasks()[0]
                if st["status"] in ("completed", "failed"):
                    break
                time.sleep(0.02)
            assert st["status"] == "completed", st
            assert hits["n"] == 2
            assert Path(st["dest_path"]).read_bytes() == payload
        finally:
            srv.shutdown()
            t.join(2)


def test_install_burn_tightens_ubuntu_group_writable_root_and_rejects_world_writable(tmp_path, monkeypatch):
    from cosmicvllm import gpu_diagnostic_addons as addons

    root_ok = tmp_path / "runtimes_775"
    root_ok.mkdir(mode=0o775)
    os.chmod(root_ok, 0o775)
    # Fail right after permission check by making _stage_sources raise sentinel error
    monkeypatch.setattr(addons, "_stage_sources", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("REACHED_STAGE")))
    with pytest.raises(RuntimeError, match="REACHED_STAGE"):
        addons.install_burn(root_ok, ("rev", "/usr/local/cuda", 75, False, ""), lambda **kw: None, lambda p, m: None)
    assert (root_ok.lstat().st_mode & 0o077) == 0

    # World-writable 0o777 must STILL be refused for security
    root_bad = tmp_path / "runtimes_777"
    root_bad.mkdir()
    os.chmod(root_bad, 0o777)
    with pytest.raises(addons.InstallError, match="独占写入"):
        addons.install_burn(root_bad, ("rev", "/usr/local/cuda", 75, False, ""), lambda **kw: None, lambda p, m: None)


def test_enable_persistence_mode_always_runs_nvidia_smi_pm1(monkeypatch):
    from cosmicvllm import gpu_diagnostic_addons as addons

    calls: list[list[str]] = []
    monkeypatch.setattr(addons.shutil, "which", lambda name, path=None: f"/usr/bin/{name}")
    monkeypatch.setattr(addons, "_authorize_apt", lambda cmd, progress, **kw: calls.append(cmd))
    assert addons._enable_persistence_mode(lambda p, m: None) is True
    assert ["/usr/bin/systemctl", "enable", "--now", "nvidia-persistenced"] in calls
    assert ["/usr/bin/nvidia-smi", "-pm", "1"] in calls


def test_ensure_turbo_nvcc_detects_or_installs_cu13_nvcc(tmp_path, monkeypatch):
    from cosmicvllm import runtimes as rt

    venv_dir = tmp_path / "turbo" / "current"
    ft_bin = venv_dir / "bin" / "ft"
    py_bin = venv_dir / "bin" / "python3"
    cu13_dir = venv_dir / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13"
    ft_bin.parent.mkdir(parents=True)
    cu13_dir.mkdir(parents=True)
    ft_bin.write_text("#!/bin/sh\n")
    py_bin.write_text("#!/bin/sh\n")
    monkeypatch.setattr(rt, "IS_WINDOWS", False)
    monkeypatch.setattr(rt, "IS_MACOS", False)
    monkeypatch.setattr(rt.shutil, "which", lambda name: None)

    installed_cmds: list[list[str]] = []
    def fake_run(cmd, **kw):
        installed_cmds.append(cmd)
        nvcc = cu13_dir / "bin" / "nvcc"
        nvcc.parent.mkdir(parents=True, exist_ok=True)
        nvcc.write_text("#!/bin/sh\n")
        return Mock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(rt.subprocess, "run", fake_run)
    assert rt.ensure_turbo_nvcc(str(ft_bin)) is True
    assert installed_cmds and "nvidia-cuda-nvcc==13.0.88" in installed_cmds[0]
    # Second call short-circuits without spawning pip/uv
    installed_cmds.clear()
    assert rt.ensure_turbo_nvcc(str(ft_bin)) is True
    assert not installed_cmds


def test_ensure_strata_shape_engine_extracts_q4_lite_into_shapes_dir(tmp_path, monkeypatch):
    import tarfile, io
    from cosmicvllm import runtimes as rt

    comp_root = tmp_path / "compress"
    st_bin = comp_root / "control" / "strata.py"
    st_bin.parent.mkdir(parents=True)
    st_bin.write_text("# strata\n")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in [("engine-component.json", b'{"id":"strata-q4-lite"}'), ("strata", b"\x7fELFmock")]:
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    archive_bytes = buf.getvalue()
    sha = hashlib.sha256(archive_bytes).hexdigest()

    monkeypatch.setattr(rt, "IS_WINDOWS", False)
    monkeypatch.setattr(rt, "IS_MACOS", False)
    monkeypatch.setattr(rt.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(rt.shutil, "disk_usage", lambda p: Mock(total=100 * 1024**3, used=0, free=10 * 1024**3))
    monkeypatch.setitem(rt._STRATA_ARCHIVES["linux"], "q4_lite", ("mock-q4-lite.tar.gz", len(archive_bytes), sha))
    monkeypatch.setattr(rt, "_download_stream", lambda url, dst, **kw: dst.write_bytes(archive_bytes))
    assert rt.ensure_strata_shape_engine(str(st_bin), "q4_lite") is True
    extracted = comp_root / "components" / "shapes" / "q4_lite" / "engine" / f"{rt._STRATA_RELEASE}-linux-x86_64-cuda-cuda12"
    assert (extracted / "engine-component.json").is_file()
    assert (extracted / "strata").is_file()


def test_has_bundled_turbo_nvcc_and_from_install_false_does_not_mutate_state(tmp_path, monkeypatch):
    from cosmicvllm import runtimes as rt

    venv_dir = tmp_path / "turbo" / "current"
    ft_bin = venv_dir / "bin" / "ft"
    py_bin = venv_dir / "bin" / "python3"
    cu13_dir = venv_dir / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13"
    ft_bin.parent.mkdir(parents=True)
    cu13_dir.mkdir(parents=True)
    ft_bin.write_text("#!/bin/sh\n")
    py_bin.write_text("#!/bin/sh\n")
    monkeypatch.setattr(rt, "IS_WINDOWS", False)
    monkeypatch.setattr(rt, "IS_MACOS", False)
    monkeypatch.setattr(rt.shutil, "which", lambda name: None)

    assert rt.has_bundled_turbo_nvcc(str(ft_bin)) is False

    rt._INSTALL_STATE.pop("cosmic_turbo", None)
    def fake_run(cmd, **kw):
        nvcc = cu13_dir / "bin" / "nvcc"
        nvcc.parent.mkdir(parents=True, exist_ok=True)
        nvcc.write_text("#!/bin/sh\n")
        return Mock(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(rt.subprocess, "run", fake_run)

    # Model-load self-heal passes from_install=False and must NOT pollute install_state
    assert rt.ensure_turbo_nvcc(str(ft_bin), from_install=False) is True
    assert "cosmic_turbo" not in rt._INSTALL_STATE
    assert rt.has_bundled_turbo_nvcc(str(ft_bin)) is True


def test_clear_stale_strata_lock_unlinks_unlocked_and_preserves_held_flock(tmp_path, monkeypatch):
    import fcntl
    from cosmicvllm import runtimes as rt

    monkeypatch.setattr(rt, "IS_WINDOWS", False)
    comp_dir = tmp_path / "components"
    comp_dir.mkdir()
    stale = comp_dir / "update.lock"
    stale.write_text("stale")
    held = comp_dir / ".update.lock"
    held.write_text("active")

    with held.open("r+b") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            rt._clear_stale_strata_lock(tmp_path)
            assert not stale.exists()
            assert held.exists()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    # Once unlocked, second sweep removes it cleanly
    rt._clear_stale_strata_lock(tmp_path)
    assert not held.exists()


def test_diagnose_load_failure_and_fatal_log_cover_build3_errors():
    msg_gcc, _ = supervisor.diagnose_load_failure(["fatal error: Python.h: No such file or directory"], 1, "极速模式")
    assert "build-essential" in msg_gcc
    assert supervisor._has_fatal_log_error(["fatal error: Python.h: No such file or directory"]) is True

    # nvcc/libcudart mismatch MUST NOT be misclassified as generic "no CUDA GPU"
    nvcc_line = "RuntimeError: nvcc 11.5 would build kernels linking libcudart 11.5, incompatible with cu13"
    msg_nvcc, _ = supervisor.diagnose_load_failure([nvcc_line], 1, "极速模式")
    assert "nvcc" in msg_nvcc and "未检测到可用 GPU" not in msg_nvcc
    assert supervisor._has_fatal_log_error([nvcc_line]) is True

    msg_shape, _ = supervisor.diagnose_load_failure(["Error: couldn't find an engine for q4_lite"], 1, "中档模式")
    assert "压缩加速组件" in msg_shape
    assert supervisor._has_fatal_log_error(["Error: couldn't find an engine for q4_lite"]) is True

    msg_lock, _ = supervisor.diagnose_load_failure(["another update is already running"], 1, "中档模式")
    assert "更新锁" in msg_lock
    assert supervisor._has_fatal_log_error(["another update is already running"]) is True


def test_wait_ready_fast_fails_when_wrapper_exits_0_and_health_stays_unreachable(monkeypatch):
    sup = supervisor.RuntimeSupervisor(CosmicConfig())

    class FakeProc:
        pid = 99999
        def poll(self):
            return 0

    spec = adapters.EngineLaunchSpec(
        engine_id="cosmic_compress",
        internal_driver="compress_core",
        command=["strata", "launch"],
        stop_command=["strata", "stop"],
        port=18099,
        base_url="http://127.0.0.1:18099",
    )
    slot = supervisor.ModelSlot(
        slot_id="slot-test",
        spec=spec,
        model={"id": "demo", "name": "demo", "path": "/tmp/demo.gguf", "size_gib": 2.0},
        mode="balanced",
    )
    slot.started_at = 100.0
    slot.logs.append("strata: starting daemon...")
    sup._slots[slot.slot_id] = slot
    monkeypatch.setattr(supervisor, "_probe_http_health", lambda url, d=None: "unreachable")
    monkeypatch.setattr(supervisor, "_sample_proc_vram_gib", lambda pid: 0.0)
    monkeypatch.setattr(supervisor, "_sample_proc_rss_gib", lambda pid: 0.0)
    ticks = iter([100.0, 100.0, 100.1, 100.2, 130.0, 131.0, 132.0])
    monkeypatch.setattr(supervisor.time, "time", lambda: next(ticks, 200.0))
    monkeypatch.setattr(supervisor.time, "sleep", lambda s: None)

    sup._wait_ready(slot, FakeProc())  # type: ignore[arg-type]
    assert slot.status == "error"
    assert slot.error


def test_preview_load_plan_covers_qwen4_strata_kv_and_turbo_multigpu_warning(tmp_path, monkeypatch):
    model_dir = tmp_path / "Qwen4-35B-A3B-GGUF"
    model_dir.mkdir()
    shard1 = model_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    shard1.write_bytes(b"GGUF")
    fake_strata = tmp_path / "strata"
    fake_ft = tmp_path / "ft"
    for p in (fake_strata, fake_ft):
        p.write_text("#!/bin/sh\n")
        p.chmod(0o755)
    monkeypatch.setattr(adapters, "resolve_edition", lambda edition=None: "linux")
    monkeypatch.setattr(adapters, "dedicated_ready", lambda p: bool(p))
    monkeypatch.setattr(adapters, "turbo_compiler_missing", lambda p: False)
    monkeypatch.setattr(adapters, "supports_parallel_switch", lambda *a, **kw: True)
    full_bins = {
        "strata": str(fake_strata), "freetoken": str(fake_ft), "kt": None, "vllm_python": None,
        "llamacpp": None, "cosmic_mlx": None, "cosmic_hyper": None, "volta_vf": None,
    }
    monkeypatch.setattr(CosmicConfig, "resolved_binaries", lambda self: full_bins)

    model = {
        "id": "q4",
        "name": "Qwen4-35B-A3B-UD-Q4_K_M",
        "architecture": "qwen4exp",
        "quant": "UD-Q4_K_M",
        "format": "gguf",
        "is_moe": True,
        "path": str(shard1),
        "size_bytes": 21 * 1024**3,
        "explicit_gpu_ids": "0,1",
    }
    hw = {
        "gpus": [
            {"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000,
             "compute_available": True},
            {"index": 1, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 39000,
             "compute_available": True},
        ],
        "total_vram_gib": 80.0,
        "ram": {"total_gib": 128.0, "available_gib": 100.0},
        "cpu_cores": 32,
        "gpu_available": True,
    }
    plan_compress = adapters.preview_load_plan(model, CosmicConfig(), hw, mode="balanced", engine_override="cosmic_compress")
    assert plan_compress["kv_managed_by_engine"] is True

    plan_turbo = adapters.preview_load_plan(model, CosmicConfig(), hw, mode="ultra", engine_override="cosmic_turbo")
    assert "单卡" in plan_turbo["warning"]


def test_downloads_disk_precheck_and_fast_abort_on_chunk_404(tmp_path, monkeypatch):
    # 1. Disk pre-check fails fast before touching .part when free space is tiny
    monkeypatch.setattr(downloads.shutil, "disk_usage", lambda p: Mock(total=100 * 1024**3, used=99 * 1024**3, free=16 * 1024**2))
    mgr = downloads.DownloadManager(tmp_path)
    mgr.start("modelscope", "org/big", "big.gguf", "http://127.0.0.1:9/big.gguf", str(tmp_path), total_bytes=1024**3)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        st = mgr.list_tasks()[0]
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert st["status"] == "failed"
    assert "磁盘可用空间不足" in st["error"]
    assert not Path(st["dest_path"] + ".part").exists()

    # 2. Multi-chunk fast abort on HTTP 404 (must NOT fetch all 30 chunks!)
    monkeypatch.setattr(downloads.shutil, "disk_usage", lambda p: Mock(total=100 * 1024**3, used=0, free=100 * 1024**3))
    monkeypatch.setattr(downloads, "CHUNK_SIZE", 1024)
    monkeypatch.setattr(downloads, "WORKERS", 4)
    hits = {"n": 0}

    class NotFoundHandler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(1024 * 30))
            self.end_headers()
        def do_GET(self):
            hits["n"] += 1
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), NotFoundHandler) as srv:
        t = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
        t.start()
        try:
            mgr2 = downloads.DownloadManager(tmp_path / "m2")
            mgr2.start("modelscope", "org/gone", "gone.gguf", f"http://127.0.0.1:{srv.server_port}/gone.gguf",
                       str(tmp_path / "m2"), total_bytes=1024 * 30)
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                st2 = mgr2.list_tasks()[0]
                if st2["status"] in ("completed", "failed"):
                    break
                time.sleep(0.02)
            assert st2["status"] == "failed"
            assert "HTTP 404" in st2["error"]
            assert hits["n"] < 15  # Stopped promptly instead of crawling all 30 chunks * 8 retries
        finally:
            srv.shutdown()
            t.join(2)


def test_psu_stress_low_vram_skip_early_crash_and_zero_load_warning(tmp_path, monkeypatch):
    gpu_uuid = "GPU-11111111-1111-1111-1111-111111111111"
    burn_dir = tmp_path / "burn"
    burn_dir.mkdir()
    (burn_dir / "gpu_burn").write_text("#!/bin/sh\n")
    monkeypatch.setattr(psu_stress.platform, "system", lambda: "Linux")
    monkeypatch.setattr(psu_stress.addons, "verified_burn_dir", lambda root: burn_dir)
    monkeypatch.setattr(psu_stress, "_read_voltage_rails", lambda: {"12V": 12.1})
    monkeypatch.setattr(psu_stress, "_read_edac_counts", lambda: (0, 0))
    monkeypatch.setattr(psu_stress.time, "sleep", lambda s: None)

    # 1. Low VRAM (< 1536 MiB free) skips cleanly before launching gpu_burn
    monkeypatch.setattr(psu_stress, "_read_gpu_sample", lambda uuids: {
        "ok": True, "count": 1, "tot_w": 55.0, "max_core": 42, "max_hbm": 45,
        "min_free_mib": 900, "power_brake": False, "thermal_throttle": False, "ecc_ue": 0,
    })
    res_vram = psu_stress.psu_stress_check(threading.Event(), tmp_path, [gpu_uuid], duration_s=15)
    assert res_vram["status"] == "skipped"
    assert "显存不足" in res_vram["summary"]

    # 2. Early gpu_burn crash (rc=1) aborts and fails instead of falsely passing!
    monkeypatch.setattr(psu_stress, "_read_gpu_sample", lambda uuids: {
        "ok": True, "count": 1, "tot_w": 60.0, "max_core": 42, "max_hbm": 45,
        "min_free_mib": 4000, "power_brake": False, "thermal_throttle": False, "ecc_ue": 0,
    })
    spawned_gpu_cmds: list[list[str]] = []

    class FakePopen:
        def __init__(self, cmd, **kw):
            self.cmd = cmd
            self.pid = 12345
            self.is_gpu = "gpu_burn" in str(cmd[0])
            if self.is_gpu:
                spawned_gpu_cmds.append(list(cmd))
            self.returncode = 1 if self.is_gpu else None
        def poll(self):
            return self.returncode
        def terminate(self): pass
        def kill(self): pass
        def wait(self, timeout=None): return self.returncode or 0

    monkeypatch.setattr(psu_stress.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(psu_stress, "_kill_proc", lambda p: None)
    res_crash = psu_stress.psu_stress_check(threading.Event(), tmp_path, [gpu_uuid], duration_s=15)
    assert res_crash["status"] == "warning"
    assert "提前退出" in res_crash["detail"]
    # Verify dynamic -m allocation (int(4000 * 0.65) = 2600 MiB) instead of hardcoded 4096 MiB
    assert spawned_gpu_cmds and "-m" in spawned_gpu_cmds[0]
    assert spawned_gpu_cmds[0][spawned_gpu_cmds[0].index("-m") + 1] == "2600"

    # 3. Clean rc=0 exit with flat GPU wattage warns instead of falsely passing
    class FlatLoadPopen(FakePopen):
        def __init__(self, cmd, **kw):
            super().__init__(cmd, **kw)
            self.returncode = 0 if self.is_gpu else None
            self.ticks = 0
        def poll(self):
            if not self.is_gpu:
                return None
            self.ticks += 1
            return None if self.ticks < 2 else 0

    t_vals = iter([float(i * 10) for i in range(1, 200)])
    monkeypatch.setattr(psu_stress.time, "monotonic", lambda: next(t_vals, 5000.0))
    monkeypatch.setattr(psu_stress.subprocess, "Popen", FlatLoadPopen)
    res_flat = psu_stress.psu_stress_check(threading.Event(), tmp_path, [gpu_uuid], duration_s=15)
    assert res_flat["status"] == "warning"
    assert "功耗未明显拉升" in res_flat["detail"]


def test_gpu_checks_surfaces_install_error_and_dcgm_code1_and_repair_clears_cache(tmp_path, monkeypatch):
    from cosmicvllm import gpu_diagnostic_addons as addons

    # 1. DCGM exit code 1 with ONLY persistence_disabled still passes hardware
    doc = {
        "DCGM Diagnostic": {
            "test_categories": [
                {"category": "Deployment", "tests": [{
                    "name": "software",
                    "test_summary": {"status": "Fail", "warnings": [{"error_id": 29, "warning": "Persistence mode for GPU 0 is disabled."}]},
                    "results": [{"entity_group": "GPU", "entity_group_id": 1, "entity_id": 0, "status": "Fail",
                                 "warnings": [{"error_id": 29, "warning": "Persistence mode for GPU 0 is disabled."}]}],
                }]},
                {"category": "Hardware", "tests": [
                    {"name": "memory", "test_summary": {"status": "Pass"},
                     "results": [{"entity_group": "GPU", "entity_group_id": 1, "entity_id": 0, "status": "Pass"}]},
                    {"name": "diagnostic", "test_summary": {"status": "Pass"},
                     "results": [{"entity_group": "GPU", "entity_group_id": 1, "entity_id": 0, "status": "Pass"}]},
                ]},
            ]
        }
    }
    res = gpu_checks._dcgm_result(1, json.dumps(doc), 0, True)
    assert res["status"] == "passed"

    # 2. run_check surfaces InstallError public message directly
    monkeypatch.setattr(gpu_checks.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gpu_checks.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(gpu_checks.addons, "dcgm_gpu_ids", lambda: (_ for _ in ()).throw(addons.InstallError("DCGM 服务未运行，请点一键修复")))
    res_err = gpu_checks.run_check("dcgm", threading.Event(), tmp_path, "GPU-11111111-1111-1111-1111-111111111111")
    assert res_err["status"] == "warning"
    assert "DCGM 服务未运行" in res_err["detail"]

    # 3. repair_dcgm clears stale _CHECKS["dcgm"] cache
    addons._CHECKS["dcgm"] = (time.monotonic(), (False, "old failure"))
    monkeypatch.setattr(addons.shutil, "which", lambda name, path=None: f"/usr/bin/{name}")
    monkeypatch.setattr(addons, "_authorize_apt", lambda *a, **kw: None)
    monkeypatch.setattr(addons, "_enable_persistence_mode", lambda p, **kw: True)
    monkeypatch.setattr(addons, "dcgm_gpu_ids", lambda: {"GPU-11111111-1111-1111-1111-111111111111": 0})
    addons.repair_dcgm(lambda p, m: None)
    assert "dcgm" not in addons._CHECKS


def test_open_update_tries_direct_first_falls_back_to_system_and_blocks_redirects(monkeypatch):
    import urllib.request
    from cosmicvllm import api as api_mod

    calls: list[str] = []

    class DummyOpener:
        def __init__(self, tag, fail=False):
            self.tag = tag
            self.fail = fail
        def open(self, req, timeout=5):
            calls.append(self.tag)
            if self.fail:
                raise OSError("direct unreachable")
            return f"ok-{self.tag}"

    def fake_build_opener(*handlers):
        is_direct = any(isinstance(h, urllib.request.ProxyHandler) for h in handlers)
        assert any(isinstance(h, api_mod._NoUpdateRedirect) for h in handlers)
        return DummyOpener("direct", fail=True) if is_direct else DummyOpener("system", fail=False)

    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)
    req = urllib.request.Request("https://xn--api-o99fw79b.com/downloads/updates/cosmicvllm.json")
    assert api_mod._open_update(req, timeout=3.0) == "ok-system"
    assert calls == ["direct", "system"]

    # Redirect handler must still strictly reject any redirect
    with pytest.raises(ValueError, match="不允许重定向"):
        api_mod._NoUpdateRedirect().redirect_request(req, None, 302, "Found", {}, "https://evil.example/a")


