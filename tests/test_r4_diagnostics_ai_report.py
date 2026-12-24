"""Tests for M4: 5-stage diagnostics, isolated GPU Burn, Windows parity & local-only AI report."""
from __future__ import annotations

import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cosmicvllm import (
    diagnostic_probes,
    diagnostic_report,
    gpu_checks,
    hardware_diagnostics as jobs,
    psu_stress,
    windows_burn,
)

GPU0 = "GPU-11111111-2222-3333-4444-555555555555"
GPU1 = "GPU-66666666-2222-3333-4444-555555555555"


def _ok_result(summary: str = "ok", **metrics: str) -> dict:
    return {
        "status": "passed",
        "summary": summary,
        "detail": "test detail",
        "metrics": [{"label": k, "value": v} for k, v in metrics.items()],
    }


def _wait_job(diag: jobs.HardwareDiagnostics, owner: str, expected: str = "completed") -> dict:
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        snap = diag.snapshot(owner)
        if snap.get("state") not in {"running", "stopping"}:
            assert snap.get("state") == expected, snap
            return snap
        time.sleep(0.01)
    pytest.fail(f"Timed out waiting for job state {expected}")


def test_steps_all_contains_all_five_core_stages_and_persists_latest_json(tmp_path, monkeypatch):
    assert jobs.STEPS["all"] == ("dcgm", "gpu_burn", "memory", "cpu", "psu", "health", "disk", "board")

    monkeypatch.setattr(jobs.platform, "system", lambda: "Linux")
    monkeypatch.setattr(jobs, "cpu_check", lambda cancel: _ok_result("CPU ok", 单线程用时="120 ms"))
    monkeypatch.setattr(jobs, "memory_check", lambda cancel: _ok_result("RAM ok", 抽测范围="64 MiB"))
    monkeypatch.setattr(jobs, "disk_check", lambda cancel, d: _ok_result("Disk ok", 顺序写入="1500 MiB/s"))
    monkeypatch.setattr(jobs, "_local_directory", lambda d: True)
    monkeypatch.setattr(jobs, "read_health", lambda: {
        "board": _ok_result("Board ok"),
        "disk": _ok_result("Health ok"),
    })
    monkeypatch.setattr(gpu_checks, "run_check", lambda key, cancel, root, uuid, **kw: (
        kw["telemetry_out"].update({"peak_watts": 285.0, "peak_core_c": 71, "gflops": 18200.0})
        or _ok_result(f"{key} ok", 算力="18200 GFLOPS")
    ))
    monkeypatch.setattr(psu_stress, "psu_stress_check", lambda cancel, root, uuids, **kw: (
        kw["telemetry_out"].update({
            "peak_gpu_w": 560.0, "peak_core_c": 74, "idle_rails": {"12V": 12.12},
            "min_rails": {"12V": 11.98}, "droop_12v_pct": 1.16, "pulses_done": 3, "pulse_count": 3,
        })
        or _ok_result("PSU ok", 显卡峰值功耗="560 W")
    ))

    class FakeSup:
        def status(self):
            return {
                "slot_id": "slot-a",
                "status": "ready",
                "mode": "max_speed",
                "engine_id": "cosmic_turbo",
                "served_model_id": "Qwen3-30B-Q4",
                "model": {"id": "m-qwen30b", "name": "Qwen3-30B-Q4", "path": "/secret/home/user/model.gguf"},
                "api_key": "sk-secret-do-not-persist",
                "slots": [],
            }

    diag = jobs.HardwareDiagnostics(data_dir=tmp_path)
    started = diag.start(
        "owner-1", "all", "data", tmp_path,
        gpu_targets=[(0, GPU0)],
        gpu_burn_duration_s=20,
        supervisor=FakeSup(),
        data_dir=tmp_path,
    )
    assert started is not None
    assert started["steps"] == ["dcgm", "gpu_burn", "memory", "cpu", "psu", "health", "disk", "board"]
    finished = _wait_job(diag, "owner-1", "completed")
    assert [r["key"] for r in finished["results"]] == list(jobs.STEPS["all"])
    tel = finished["telemetry"]
    assert tel["prior_model_id"] == "m-qwen30b"
    assert tel["psu"]["peak_gpu_w"] == 560.0
    assert tel["gpus"][0]["peak_core_c"] == 71

    persisted = tmp_path / "diagnostics" / "latest.json"
    assert persisted.is_file()
    raw_txt = persisted.read_text(encoding="utf-8")
    assert "sk-secret-do-not-persist" not in raw_txt
    assert "/secret/home/user/model.gguf" not in raw_txt
    reloaded = jobs.load_latest_telemetry(tmp_path)
    assert reloaded is not None and reloaded["job_id"] == finished["id"]
    assert reloaded["prior_model_id"] == "m-qwen30b"


def test_macos_scope_all_and_gpu_execute_without_not_implemented(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(gpu_checks.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(psu_stress.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(jobs, "read_health", lambda: {
        "board": {"status": "skipped", "summary": "macOS 跳过", "detail": "", "metrics": []},
        "disk": {"status": "skipped", "summary": "macOS 跳过", "detail": "", "metrics": []},
    })
    # Keep PSU and disk/cpu/memory real or fast without timing out under CPU load
    monkeypatch.setattr(psu_stress, "psu_stress_check", lambda cancel, root, uuids, **kw: _ok_result("macOS CPU PSU ok"))
    monkeypatch.setattr(jobs, "disk_check", lambda cancel, d: _ok_result("APFS ok", 顺序写入="2400 MiB/s"))
    monkeypatch.setattr(diagnostic_probes, "_available_bytes", lambda: 650 * 1024**2)
    if os.uname().sysname != "Darwin":
        monkeypatch.setattr(jobs, "_darwin_local_directory", lambda p: True)

    diag = jobs.HardwareDiagnostics(data_dir=tmp_path)
    job = diag.start("mac-owner", "all", "data", tmp_path, gpu_burn_duration_s=5, data_dir=tmp_path)
    assert job is not None
    assert job["steps"] == list(jobs.STEPS["all"])
    done = _wait_job(diag, "mac-owner", "completed")
    by_key = {r["key"]: r for r in done["results"]}
    assert by_key["dcgm"]["status"] == "skipped"
    assert "Linux NVIDIA" in by_key["dcgm"]["summary"]
    assert by_key["gpu_burn"]["status"] in ("limited", "passed")
    assert by_key["cpu"]["status"] == "passed"
    assert by_key["memory"]["status"] in ("passed", "skipped")
    assert by_key["psu"]["status"] == "passed"

    # scope="gpu" on macOS must also NOT raise NotImplementedError
    job_gpu = diag.start("mac-owner", "gpu", "data", tmp_path, gpu_burn_duration_s=5, data_dir=tmp_path)
    assert job_gpu is not None
    done_gpu = _wait_job(diag, "mac-owner", "completed")
    assert [r["key"] for r in done_gpu["results"]] == ["dcgm", "gpu_burn"]


def test_isolated_gpu_burn_conflict_and_force_isolate_eject_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gpu_checks.platform, "system", lambda: "Linux")

    diag = jobs.HardwareDiagnostics(data_dir=tmp_path)
    with pytest.raises(ValueError):
        diag.start("u", "gpu_burn", "data", tmp_path, gpu_targets=[(0, GPU0)], gpu_burn_duration_s=3)
    with pytest.raises(ValueError):
        diag.start("u", "gpu_burn", "data", tmp_path, gpu_targets=[(0, GPU0)], gpu_burn_duration_s=601)

    state = {"ejected": False}

    class FakeSup:
        def managed_slot_pids(self):
            return {} if state["ejected"] else {4321: "slot-live"}

        def status(self):
            if state["ejected"]:
                return {"status": "idle", "slots": []}
            return {
                "slot_id": "slot-live",
                "status": "ready",
                "mode": "max_speed",
                "engine_id": "cosmic_turbo",
                "served_model_id": "Qwen3-30B-A3B",
                "model": {"id": "qwen3-30b", "name": "Qwen3-30B-A3B"},
                "gpu_ids": "0",
                "context_length": 32768,
                "options": {"tensor_parallel": 1},
                "slots": [{
                    "slot_id": "slot-live",
                    "status": "ready",
                    "mode": "max_speed",
                    "engine_id": "cosmic_turbo",
                    "served_model_id": "Qwen3-30B-A3B",
                    "model": {"id": "qwen3-30b", "name": "Qwen3-30B-A3B"},
                    "gpu_ids": "0",
                    "context_length": 32768,
                    "options": {},
                }],
            }

        def eject(self, slot_id=None):
            state["ejected"] = True
            return {"status": "idle", "slots": []}

    monkeypatch.setattr(
        gpu_checks,
        "_query_compute_apps_by_gpu",
        lambda uuids=None: [] if state["ejected"] else [
            {"pid": 4321, "process_name": "python", "used_mib": 18500, "gpu_uuid": GPU0}
        ],
    )

    sup = FakeSup()
    # 1. Without force_isolate -> 409 conflict error
    with pytest.raises(gpu_checks.GpuIsolationConflictError) as exc_info:
        diag.start(
            "u", "all", "data", tmp_path,
            gpu_targets=[(0, GPU0)],
            gpu_burn_duration_s=45,
            gpu_burn_isolated=True,
            force_isolate=False,
            supervisor=sup,
            data_dir=tmp_path,
        )
    assert exc_info.value.status_code == 409
    assert exc_info.value.occupied_mib == 18500
    assert exc_info.value.colliding_pids[0]["pid"] == 4321
    assert exc_info.value.colliding_slots[0]["slot_id"] == "slot-live"

    # 2. With force_isolate=True -> records prior_model_id, ejects slot, verifies VRAM free, runs ONLY gpu_burn
    burn_durations: list[int] = []
    monkeypatch.setattr(
        gpu_checks,
        "run_check",
        lambda key, cancel, root, uuid, **kw: (
            burn_durations.append(kw["duration_s"]) or _ok_result("Burn 45s ok", 目标时长="45 秒")
        ),
    )
    job = diag.start(
        "u", "all", "data", tmp_path,
        gpu_targets=[(0, GPU0)],
        gpu_burn_duration_s=45,
        gpu_burn_isolated=True,
        force_isolate=True,
        supervisor=sup,
        data_dir=tmp_path,
    )
    assert job is not None
    assert state["ejected"] is True
    assert job["steps"] == ["gpu_burn"]
    assert job["prior_model_id"] == "qwen3-30b"
    done = _wait_job(diag, "u", "completed")
    assert burn_durations == [45]
    assert done["telemetry"]["prior_model_id"] == "qwen3-30b"
    assert done["telemetry"]["prior_slot_config"]["context_length"] == 32768


def test_thermal_cutoffs_na_mem_temp_root_diag_and_psu_thresholds(tmp_path, monkeypatch):
    # 1. Consumer GPU [N/A] memory temp passes cleanly; 82°C core or 88°C HBM aborts
    monkeypatch.setattr(gpu_checks, "_query", lambda cancel, uuid, q: f"{GPU0}, 75, [N/A]")
    gpu_checks._temperature(threading.Event(), GPU0)

    monkeypatch.setattr(gpu_checks, "_query", lambda cancel, uuid, q: f"{GPU0}, 82, [N/A]")
    with pytest.raises(gpu_checks._Stop) as ex_core:
        gpu_checks._temperature(threading.Event(), GPU0)
    assert ex_core.value.result["status"] == "warning"

    monkeypatch.setattr(gpu_checks, "_query", lambda cancel, uuid, q: f"{GPU0}, 72, 88")
    with pytest.raises(gpu_checks._Stop) as ex_hbm:
        gpu_checks._temperature(threading.Event(), GPU0)
    assert ex_hbm.value.result["status"] == "warning"

    # 2. Root execution guard: blocked without COSMIC_ALLOW_ROOT_DIAG=1, allowed with =1 (still SHA-256 verified)
    monkeypatch.setattr(gpu_checks.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gpu_checks.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(os, "getuid", lambda: 0, raising=False)
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    monkeypatch.delenv("COSMIC_ALLOW_ROOT_DIAG", raising=False)
    assert gpu_checks.run_check("gpu_burn", threading.Event(), tmp_path, GPU0)["status"] == "skipped"

    monkeypatch.setenv("COSMIC_ALLOW_ROOT_DIAG", "1")
    monkeypatch.setattr(gpu_checks.addons, "verified_burn_dir", lambda root: None)
    res_unverified = gpu_checks.run_check("gpu_burn", threading.Event(), tmp_path, GPU0)
    assert res_unverified["status"] == "skipped"
    assert "尚未就绪" in res_unverified["summary"]

    # 3. PSU 12V < 11.40V abort & >3.5% droop warning
    burn_dir = tmp_path / "burn"
    burn_dir.mkdir()
    (burn_dir / "gpu_burn").write_text("#!/bin/sh\n")
    monkeypatch.setattr(psu_stress.platform, "system", lambda: "Linux")
    monkeypatch.setattr(psu_stress.addons, "verified_burn_dir", lambda root: burn_dir)
    monkeypatch.setattr(psu_stress, "_read_edac_counts", lambda: (0, 0))
    monkeypatch.setattr(psu_stress, "read_xid_errors", lambda: {"available": True, "fatal_xids": []})
    monkeypatch.setattr(psu_stress.time, "sleep", lambda s: None)
    ticks = iter([float(i * 5) for i in range(1, 200)])
    monkeypatch.setattr(psu_stress.time, "monotonic", lambda: next(ticks, 5000.0))

    class OkPopen:
        def __init__(self, cmd, **kw):
            self.pid = 777
            self.is_gpu = "gpu_burn" in str(cmd[0])
            self.calls = 0
            self.returncode = 0
        def poll(self):
            if not self.is_gpu:
                return None
            self.calls += 1
            return None if self.calls < 2 else 0
        def terminate(self): pass
        def kill(self): pass
        def wait(self, timeout=None): return 0

    monkeypatch.setattr(psu_stress.subprocess, "Popen", OkPopen)
    monkeypatch.setattr(psu_stress, "_kill_proc", lambda p: None)

    sample_idx = {"n": 0}
    def fake_sample(uuids):
        sample_idx["n"] += 1
        w = 45.0 if sample_idx["n"] == 1 else 290.0
        return {
            "ok": True, "tot_w": w, "max_core": 68, "max_hbm": 0,
            "min_free_mib": 8000, "power_brake": False, "thermal_throttle": False, "ecc_ue": 0,
        }

    monkeypatch.setattr(psu_stress, "_read_gpu_sample", fake_sample)
    rail_seq = iter([{"12V": 12.10}, {"12V": 11.35}])
    monkeypatch.setattr(psu_stress, "_read_voltage_rails", lambda: next(rail_seq, {"12V": 11.35}))
    res_12v_fail = psu_stress.psu_stress_check(threading.Event(), tmp_path, [GPU0], duration_s=15)
    assert res_12v_fail["status"] == "failed"
    assert "11.40V" in res_12v_fail["detail"]

    sample_idx["n"] = 0
    ticks2 = iter([float(i * 5) for i in range(1, 200)])
    monkeypatch.setattr(psu_stress.time, "monotonic", lambda: next(ticks2, 5000.0))
    rail_seq2 = iter([{"12V": 12.20}, {"12V": 11.70}, {"12V": 11.70}, {"12V": 11.70}])
    monkeypatch.setattr(psu_stress, "_read_voltage_rails", lambda: next(rail_seq2, {"12V": 11.70}))
    res_droop_warn = psu_stress.psu_stress_check(threading.Event(), tmp_path, [GPU0], duration_s=15)
    assert res_droop_warn["status"] == "warning"
    assert "压降" in res_droop_warn["detail"] or "跌落" in res_droop_warn["detail"]


def test_windows_ctypes_burn_and_whea_parity(tmp_path, monkeypatch):
    # 1. Mock nvcuda + cublas64_12 ctypes DLLs and verify matrix computation + cleanup
    state = {"destroyed_ctx": False, "destroyed_cublas": False, "freed": 0, "sgemm_calls": 0, "corrupt": False}

    class FakeFn:
        def __init__(self, fn):
            self._fn = fn
            self.argtypes = []
            self.restype = None
        def __call__(self, *args):
            return self._fn(*args)

    def _cu_dev_get(ptr, ordinal):
        ptr._obj.value = ordinal
        return 0

    def _cu_ctx_create(ptr, flags, dev):
        ptr._obj.value = 0x1001
        return 0

    def _cu_mem_alloc(ptr, sz):
        ptr._obj.value = 0x2000 + state["freed"]
        return 0

    def _cu_mem_free(ptr):
        state["freed"] += 1
        return 0

    def _cu_ctx_destroy(ctx):
        state["destroyed_ctx"] = True
        return 0

    def _cublas_create(ptr):
        ptr._obj.value = 0x3001
        return 0

    def _cublas_destroy(h):
        state["destroyed_cublas"] = True
        return 0

    def _cublas_sgemm(*args):
        state["sgemm_calls"] += 1
        return 0

    def _cu_dtoh(host_ptr, dev_ptr, sz):
        n_elems = sz // ctypes.sizeof(ctypes.c_float)
        dim = int(n_elems ** 0.5)
        val = 999.0 if state["corrupt"] else (0.01 * 0.02 * dim)
        arr = ctypes.cast(host_ptr, ctypes.POINTER(ctypes.c_float))
        for i in range(n_elems):
            arr[i] = val
        return 0

    fake_cuda = SimpleNamespace(
        cuInit=FakeFn(lambda f: 0),
        cuDeviceGet=FakeFn(_cu_dev_get),
        cuCtxCreate_v2=FakeFn(_cu_ctx_create),
        cuCtxDestroy_v2=FakeFn(_cu_ctx_destroy),
        cuMemAlloc_v2=FakeFn(_cu_mem_alloc),
        cuMemFree_v2=FakeFn(_cu_mem_free),
        cuMemcpyHtoD_v2=FakeFn(lambda d, h, s: 0),
        cuMemcpyDtoH_v2=FakeFn(_cu_dtoh),
        cuCtxSynchronize=FakeFn(lambda: 0),
    )
    fake_cublas = SimpleNamespace(
        cublasCreate_v2=FakeFn(_cublas_create),
        cublasDestroy_v2=FakeFn(_cublas_destroy),
        cublasSgemm_v2=FakeFn(_cublas_sgemm),
    )
    monkeypatch.setattr(windows_burn, "_load_cuda_and_cublas", lambda: (fake_cuda, fake_cublas))

    # Deterministic monotonic clock to complete 2 loops quickly
    t_iter = iter([0.0, 0.0, 0.2, 2.0])
    monkeypatch.setattr(windows_burn.time, "monotonic", lambda: next(t_iter, 2.0))
    res = windows_burn.run_ctypes_burn_loop(0, 1, matrix_dim=64)
    assert res["ok"] is True
    assert res["errors"] == 0
    assert res["iterations"] == 6
    assert state["sgemm_calls"] == 6
    assert state["destroyed_ctx"] and state["destroyed_cublas"] and state["freed"] == 3

    # Corrupted matrix comparison detects error
    state["corrupt"] = True
    t_iter2 = iter([0.0, 0.0, 0.2, 2.0])
    monkeypatch.setattr(windows_burn.time, "monotonic", lambda: next(t_iter2, 2.0))
    res_bad = windows_burn.run_ctypes_burn_loop(0, 1, matrix_dim=64)
    assert res_bad["ok"] is False and res_bad["errors"] > 0

    # 2. poll_nvidia_smi handles [N/A] consumer memory temp cleanly
    monkeypatch.setattr(
        windows_burn.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess([], 0, f"{GPU0}, 0, 310.5, 74, [N/A], Not Active, Not Active, 0, 12000, 2520, 10501\n"),
    )
    polled = windows_burn.poll_nvidia_smi([GPU0])
    assert polled["ok"] is True
    assert polled["tot_w"] == 310.5
    assert polled["max_core"] == 74
    assert polled["max_hbm"] is None

    # 3. Windows WHEA delta triggers failure in run_windows_gpu_burn
    monkeypatch.setattr(
        windows_burn.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess([], 0, f"{GPU0}, 0, 55.0, 42, [N/A], Not Active, Not Active, 0, 12000, 1800, 10501\n"),
    )
    whea_seq = iter([
        {"available": True, "count": 0, "pci_gpu_count": 0},
        {"available": True, "count": 2, "pci_gpu_count": 1},
    ])
    monkeypatch.setattr(windows_burn, "poll_windows_whea_errors", lambda: next(whea_seq))

    class FakeWinProc:
        returncode = 0
        stdout = None
        def poll(self): return 0
        def terminate(self): pass
        def kill(self): pass
        def wait(self, timeout=None): return 0

    monkeypatch.setattr(windows_burn, "start_windows_burn_process", lambda *a, **kw: (FakeWinProc(), None))
    res_whea = windows_burn.run_windows_gpu_burn(threading.Event(), tmp_path, GPU0, duration_s=10)
    assert res_whea["status"] == "failed"
    assert "WHEA" in res_whea["summary"]

    # 4. Windows psu_stress_check uses windows_burn.start_windows_burn_process and aborts on WHEA delta
    monkeypatch.setattr(psu_stress.platform, "system", lambda: "Windows")
    monkeypatch.setattr(psu_stress, "_read_gpu_sample", lambda uuids: {
        "ok": True, "tot_w": 280.0, "max_core": 64, "max_hbm": 0,
        "min_free_mib": 10000, "power_brake": False, "thermal_throttle": False, "ecc_ue": 0,
    })
    monkeypatch.setattr(psu_stress, "_read_voltage_rails", lambda: {})
    monkeypatch.setattr(psu_stress, "_read_edac_counts", lambda: (0, 0))
    monkeypatch.setattr(psu_stress.time, "sleep", lambda s: None)
    t_psu = iter([float(i * 5) for i in range(1, 200)])
    monkeypatch.setattr(psu_stress.time, "monotonic", lambda: next(t_psu, 5000.0))

    win_gpu_starts: list[tuple] = []

    class DummyCpuProc:
        pid = 9001
        def poll(self): return None
        def terminate(self): pass
        def kill(self): pass
        def wait(self, timeout=None): return 0

    monkeypatch.setattr(psu_stress.subprocess, "Popen", lambda *a, **kw: DummyCpuProc())
    monkeypatch.setattr(psu_stress, "_kill_proc", lambda p: None)
    monkeypatch.setattr(
        windows_burn,
        "start_windows_burn_process",
        lambda uuids, indices, dur, mem, root: (win_gpu_starts.append((uuids, indices, dur, mem)) or (FakeWinProc(), None)),
    )
    whea_psu = iter([{"available": True, "count": 0}, {"available": True, "count": 1}])
    monkeypatch.setattr(psu_stress, "read_whea_status", lambda: next(whea_psu))
    tel_out: dict = {}
    res_win_psu = psu_stress.psu_stress_check(
        threading.Event(), tmp_path, [GPU0], duration_s=15, gpu_indices=[0], telemetry_out=tel_out
    )
    assert len(win_gpu_starts) >= 1
    assert res_win_psu["status"] == "failed"
    assert tel_out["whea_errors"] == 1


def test_local_diagnostic_report_loopback_only_reload_and_debranding(tmp_path, monkeypatch):
    # 1. Missing ready slot -> raises LocalModelRequiredError with prior_model_id
    class EmptySupervisor:
        def ready_slots(self):
            return []
        def select_ready_slot(self, requested_model, *, slot_id="", workload=""):
            return None

    telemetry_job = {
        "id": "job-r4-1",
        "scope": "all",
        "state": "completed",
        "prior_model_id": "qwen3-30b-q4",
        "telemetry": {
            "job_id": "job-r4-1",
            "scope": "all",
            "state": "completed",
            "platform": "Linux",
            "elapsed_ms": 48200,
            "prior_model_id": "qwen3-30b-q4",
            "stages": {
                "dcgm": {"status": "passed", "summary": "DCGM 通过", "metrics": [{"label": "计算吞吐", "value": "19.2 TFLOPS"}]},
                "gpu_burn": {"status": "passed", "summary": "GPU Burn 通过", "metrics": [{"label": "目标时长", "value": "30 秒"}]},
                "memory": {"status": "passed", "summary": "内存一致", "metrics": [{"label": "抽测范围", "value": "64 MiB"}]},
                "cpu": {"status": "passed", "summary": "CPU 通过", "metrics": [{"label": "单线程用时", "value": "142 ms"}]},
                "psu": {"status": "passed", "summary": "PSU 稳定", "metrics": [{"label": "显卡峰值功耗", "value": "548 W"}]},
            },
            "gpus": [{"gpu_index": 0, "peak_watts": 274.0, "peak_core_c": 69, "peak_hbm_c": 73, "gflops": 18950.0}],
            "psu": {"peak_gpu_w": 548.0, "peak_core_c": 71, "min_rails": {"12V": 12.04}, "droop_12v_pct": 0.9, "pulses_done": 3, "pulse_count": 3},
            "errors": {"ecc_ue_delta": 0, "edac_ce_delta": 0, "edac_ue_delta": 0, "xid_errors": 0, "whea_errors": 0},
        },
    }

    with pytest.raises(diagnostic_report.LocalModelRequiredError) as req_exc:
        diagnostic_report.generate_local_diagnostic_report(EmptySupervisor(), telemetry_job)
    assert req_exc.value.status_code == 503
    assert req_exc.value.code == "LOCAL_MODEL_REQUIRED"
    assert req_exc.value.prior_model_id == "qwen3-30b-q4"

    # 2. Hard loopback guard blocks non-loopback URLs (cloud APIs / LAN IPs)
    class RemoteSlotSupervisor:
        def __init__(self, url: str):
            self._url = url
        def ready_slots(self):
            return [{"slot_id": "s1", "backend_url": self._url, "served_model_id": "m1", "engine_label": "Cosmic 极速引擎"}]
        def select_ready_slot(self, requested_model, *, slot_id="", workload=""):
            return self.ready_slots()[0]

    for bad_url in ("https://cosmicapi.cn/v1", "https://api.openai.com", "http://192.168.1.50:18080"):
        with pytest.raises(diagnostic_report.LocalReportError) as bad_exc:
            diagnostic_report.generate_local_diagnostic_report(RemoteSlotSupervisor(bad_url), telemetry_job)
        assert bad_exc.value.status_code == 403

    # 3. Live local loopback server + proxy poisoning (trust_env=False) + auto_load_model_id + de-brand scrubbing
    captured_requests: list[dict] = []

    class LocalChatHandler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(body)
            reply = {
                "choices": [{
                    "message": {
                        "content": (
                            "## 综合健康结论\n"
                            "本次五阶段实测全部通过（GPU 峰值功耗 548 W，核心峰值温度 69°C，显存 73°C，+12V 最低 12.04V，CPU 142 ms，内存 64 MiB）。\n"
                            "当前通过 Strata、KTransformers、TurboQuant 与 DFlash / llama.cpp / vLLM 测试环境验证，NVIDIA DCGM 与 GPU Burn 均正常。"
                        )
                    }
                }]
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    # Set poisoned HTTP_PROXY to confirm trust_env=False ignores proxies completely
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")

    with ThreadingHTTPServer(("127.0.0.1", 0), LocalChatHandler) as srv:
        t = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
        t.start()
        try:
            class ReloadableSupervisor:
                def __init__(self):
                    self.loaded = False
                    self.select_calls: list[tuple[str, str]] = []
                def ready_slots(self):
                    if not self.loaded:
                        return []
                    return [{
                        "slot_id": "slot-reloaded",
                        "verified_ready": True,
                        "backend_url": f"http://127.0.0.1:{srv.server_port}",
                        "served_model_id": "Qwen3-30B-Q4",
                        "engine_label": "极速模式 · FreeToken",
                        "model": {"id": "qwen3-30b-q4", "name": "Qwen3-30B-Q4"},
                    }]
                def select_ready_slot(self, requested_model, *, slot_id="", workload=""):
                    self.select_calls.append((requested_model, slot_id))
                    slots = self.ready_slots()
                    return slots[0] if slots else None

            sup = ReloadableSupervisor()
            reload_called: list[str] = []

            def fake_reload(model_id, prior_slot_config=None):
                reload_called.append(model_id)
                sup.loaded = True

            out = diagnostic_report.generate_local_diagnostic_report(
                sup,
                telemetry_job,
                auto_load_model_id="qwen3-30b-q4",
                model_manager=fake_reload,
            )
            assert reload_called == ["qwen3-30b-q4"]
            assert out["ok"] is True
            assert out["local_only"] is True
            assert out["job_id"] == "job-r4-1"
            assert "548" in out["report_markdown"]
            assert "12.04" in out["report_markdown"]
            # Strict de-branding on both engine_label and report_markdown, preserving R3 tool names
            for forbidden in (
                "FreeToken", "Strata", "llama.cpp", "vLLM", "KTransformers",
                "DFlash", "dflash2", "TurboQuant", "ninfer", "Volta Forever", "MLX", "Cosmic vLLM",
            ):
                assert forbidden.lower() not in out["engine_label"].lower()
                assert forbidden.lower() not in out["report_markdown"].lower()
            assert "辅助预测权重" in out["report_markdown"]
            assert "Cosmic KV 压缩" in out["report_markdown"]
            assert "NVIDIA DCGM" in out["report_markdown"]
            assert "GPU Burn" in out["report_markdown"]
            # Prompt contained real 5-stage telemetry
            prompt_blob = json.dumps(captured_requests[0], ensure_ascii=False)
            assert "548" in prompt_blob and "19.2 TFLOPS" in prompt_blob and "12.04V" in prompt_blob
        finally:
            srv.shutdown()
            t.join(2)

    dirty_all = (
        "Cosmic vLLM Strata FreeToken Free Token KTransformers kt-kernel "
        "llama.cpp llama-server llama-cli ggml ik_llama vLLM ninfer Volta Forever "
        "MLX TurboQuant DFlash dflash2 NVIDIA DCGM GPU Burn"
    )
    scrubbed_all = diagnostic_report.scrub_report_text(dirty_all)
    for term in (
        "Cosmic vLLM", "Strata", "FreeToken", "Free Token", "KTransformers", "kt-kernel",
        "llama.cpp", "llama-server", "llama-cli", "ggml", "ik_llama", "vLLM", "ninfer",
        "Volta Forever", "MLX", "TurboQuant", "DFlash", "dflash2",
    ):
        assert term.lower() not in scrubbed_all.lower()
    assert "辅助预测权重" in scrubbed_all
    assert "NVIDIA DCGM" in scrubbed_all and "GPU Burn" in scrubbed_all
    class BadChatHandler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            raw = json.dumps({"choices": [{"message": {"content": "一切正常，设备很好。"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", 0), BadChatHandler) as srv2:
        t2 = threading.Thread(target=srv2.serve_forever, args=(0.02,), daemon=True)
        t2.start()
        try:
            with pytest.raises(diagnostic_report.LocalReportError):
                diagnostic_report.generate_local_diagnostic_report(
                    RemoteSlotSupervisor(f"http://127.0.0.1:{srv2.server_port}"),
                    telemetry_job,
                )
        finally:
            srv2.shutdown()
            t2.join(2)


def test_windows_emergency_abort_terminates_before_stdout_and_maps_ordinals(tmp_path, monkeypatch):
    # (a) Emergency thermal abort must terminate proc + close Job Object BEFORE reading stdout
    events: list[str] = []

    class HangingUntilKilledStdout:
        def read(self):
            events.append("stdout_read")
            if "terminated" not in events:
                raise AssertionError("stdout.read() called while process still running (deadlock risk)")
            return b""
        def close(self):
            events.append("stdout_close")

    class LiveHangingProc:
        def __init__(self):
            self.returncode = None
            self.stdout = HangingUntilKilledStdout()
        def poll(self):
            return self.returncode
        def terminate(self):
            events.append("terminate")
            self.returncode = 1
        def kill(self):
            events.append("kill")
            self.returncode = -9
        def wait(self, timeout=None):
            events.append("wait")
            return self.returncode

    with monkeypatch.context() as mp:
        mp.setattr(windows_burn, "close_win_job_object", lambda h: events.append(f"close_job:{h}"))
        mp.setattr(windows_burn.time, "sleep", lambda s: None)
        mp.setattr(windows_burn, "poll_windows_whea_errors", lambda: {"available": True, "count": 0, "records": [10]})
        smi_seq = iter([
            {
                "ok": True, "tot_w": 50.0, "max_core": 42, "max_hbm": None,
                "min_free_mib": 12000, "power_brake": False, "thermal_throttle": False, "ecc_ue": 0,
                "gpus": [{"uuid": GPU1, "index": 1, "core_temp_c": 42, "hbm_temp_c": None, "free_mib": 12000, "sm_clock_mhz": 1800}],
            },
            {
                "ok": True, "tot_w": 320.0, "max_core": 83, "max_hbm": None,
                "min_free_mib": 10000, "power_brake": False, "thermal_throttle": True, "ecc_ue": 0,
                "gpus": [{"uuid": GPU1, "index": 1, "core_temp_c": 83, "hbm_temp_c": None, "free_mib": 10000, "sm_clock_mhz": 2400}],
            },
            {
                "ok": True, "tot_w": 55.0, "max_core": 65, "max_hbm": None,
                "min_free_mib": 12000, "power_brake": False, "thermal_throttle": False, "ecc_ue": 0,
                "gpus": [{"uuid": GPU1, "index": 1, "core_temp_c": 65, "hbm_temp_c": None, "free_mib": 12000, "sm_clock_mhz": 1800}],
            },
        ])
        mp.setattr(windows_burn, "poll_nvidia_smi", lambda uuids: next(smi_seq))
        mp.setattr(windows_burn, "start_windows_burn_process", lambda *a, **kw: (LiveHangingProc(), 0xABCD))

        # Override LiveHangingProc.terminate to mark "terminated" clearly
        orig_term = LiveHangingProc.terminate
        def _term(self):
            events.append("terminated")
            return orig_term(self)
        mp.setattr(LiveHangingProc, "terminate", _term)

        res = windows_burn.run_windows_gpu_burn(threading.Event(), tmp_path, GPU1, gpu_index=1, duration_s=120)
        assert res["status"] == "warning"
        assert "83" in res["detail"] and "安全阈值" in res["detail"]
        assert "terminated" in events and "close_job:43981" in events
        if "stdout_read" in events:
            assert events.index("terminated") < events.index("stdout_read")
            assert events.index("close_job:43981") < events.index("stdout_read")

    # (b) Non-zero GPU [1] with CUDA_VISIBLE_DEVICES maps to --ordinals 0
    popen_calls: list[tuple[list[str], dict]] = []
    class DummySpawn:
        pid = 123
        def poll(self): return 0
    monkeypatch.setattr(windows_burn, "verified_windows_burn_exe", lambda root: None)
    monkeypatch.setattr(windows_burn, "assign_win_job_object", lambda proc: None)
    monkeypatch.setattr(
        windows_burn.subprocess,
        "Popen",
        lambda cmd, **kw: popen_calls.append((list(cmd), dict(kw.get("env") or {}))) or DummySpawn(),
    )
    windows_burn.start_windows_burn_process([GPU1], [1], 30, 1280, tmp_path)
    cmd_out, env_out = popen_calls[0]
    assert env_out["CUDA_VISIBLE_DEVICES"] == GPU1
    assert cmd_out[cmd_out.index("--ordinals") + 1] == "0"

    # Also verify WHEA RecordNumber set diffing handles rolling 64-event windows
    from cosmicvllm.board_health import diff_whea_events
    assert diff_whea_events({"available": True, "count": 64, "records": [1, 2, 3]}, {"available": True, "count": 64, "records": [2, 3, 4]}) == 1
    assert diff_whea_events({"available": True, "count": 2, "records": [10, 11]}, {"available": True, "count": 2, "records": [10, 11]}) == 0


def test_check_gpu_isolation_ignores_unrelated_gpu_slots(monkeypatch):
    class MultiGpuSup:
        def managed_slot_pids(self):
            return {1111: "slot-gpu0"}

        def status(self):
            return {
                "status": "ready",
                "slots": [
                    {
                        "slot_id": "slot-gpu0",
                        "status": "ready",
                        "mode": "max_speed",
                        "engine_id": "cosmic_turbo",
                        "served_model_id": "Model-On-GPU0",
                        "gpu_ids": "0",
                        "model": {"id": "m-gpu0", "name": "Model-On-GPU0", "host_cards": [{"index": 0, "gpu_uuid": GPU0}]},
                    }
                ],
            }

    monkeypatch.setattr(
        gpu_checks,
        "_query_compute_apps_by_gpu",
        lambda uuids=None: [
            {"pid": 1111, "process_name": "python", "used_mib": 19000, "gpu_uuid": GPU0}
        ] if not uuids or GPU0 in uuids else [],
    )
    monkeypatch.setattr(gpu_checks, "_resolve_gpu_indices_by_uuid", lambda uuids: {1} if uuids == [GPU1] else {0})

    # Checking isolation on GPU 1 must NOT conflict with or flag slot-gpu0
    iso_gpu1 = gpu_checks.check_gpu_isolation([GPU1], supervisor=MultiGpuSup(), gpu_indices=[1])
    assert iso_gpu1["conflict"] is False
    assert iso_gpu1["colliding_slots"] == []
    assert iso_gpu1["prior_model_id"] is None

    # Checking isolation on GPU 0 DOES detect slot-gpu0
    iso_gpu0 = gpu_checks.check_gpu_isolation([GPU0], supervisor=MultiGpuSup(), gpu_indices=[0])
    assert iso_gpu0["conflict"] is True
    assert [s["slot_id"] for s in iso_gpu0["colliding_slots"]] == ["slot-gpu0"]
    assert iso_gpu0["prior_model_id"] == "m-gpu0"


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_execute_drains_rc0_when_forked_child_holds_pipe_open_and_reaps_child(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(gpu_checks, "_temperature", lambda cancel, uuid: None)
    pid_file = tmp_path / "grandchild.pid"

    # Parent writes output, forks a child that inherits stdout and sleeps 20s, then parent exits 0 immediately.
    parent_script = (
        "import subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(20)'], stdout=sys.stdout)\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "sys.stdout.write('Tested 1 GPUs:\\n GPU 0: OK\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(0.05)\n"
    )
    code, text = gpu_checks._execute(
        [sys.executable, "-B", "-c", parent_script],
        tmp_path,
        GPU0,
        threading.Event(),
        6.0,
    )
    assert code == 0
    assert "GPU 0: OK" in text
    grandchild_pid = int(pid_file.read_text().strip())
    # Give OS a tiny moment after SIGKILL if needed, then verify grandchild was reaped
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            break
    else:
        os.kill(grandchild_pid, 9)
        pytest.fail("Lingering grandchild holding stdout pipe was not reaped")

    # Non-zero exit with a lingering grandchild holding stdout must still raise _Stop
    pid_file2 = tmp_path / "grandchild2.pid"
    fail_script = (
        "import subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(20)'], stdout=sys.stdout)\n"
        f"open({str(pid_file2)!r}, 'w').write(str(p.pid))\n"
        "sys.exit(1)\n"
    )
    with pytest.raises(gpu_checks._Stop) as ex:
        gpu_checks._execute(
            [sys.executable, "-B", "-c", fail_script],
            tmp_path,
            GPU0,
            threading.Event(),
            6.0,
        )
    assert ex.value.result["status"] == "warning"
    assert "意外退出" in ex.value.result["summary"]
    grandchild_pid2 = int(pid_file2.read_text().strip())
    deadline2 = time.monotonic() + 1.5
    while time.monotonic() < deadline2:
        try:
            os.kill(grandchild_pid2, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            break
    else:
        os.kill(grandchild_pid2, 9)
        pytest.fail("Lingering grandchild from failed parent was not reaped")
