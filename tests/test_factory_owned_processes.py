"""A shared GPU is not permission to stop other workloads."""
from __future__ import annotations

import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from cosmicvllm import system_ops as ops, supervisor as service
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines.adapters import EngineLaunchSpec


@pytest.fixture
def lab(tmp_path, monkeypatch):
    cfg = CosmicConfig()
    boss = service.RuntimeSupervisor(lambda: cfg, timing_path=tmp_path / "times.json")
    monkeypatch.setattr(ops, "_managed_runtime_roots", lambda: [tmp_path / "runtimes"])
    monkeypatch.setattr(ops, "get_hardware_snapshot", lambda **kw: {"gpus": [{"index": 0}], "used_vram_gib": 18})
    monkeypatch.setattr(ops, "_query_nvidia_compute_apps", lambda: {})
    monkeypatch.setattr(ops, "_scan_os_processes", lambda: [])
    monkeypatch.setattr(ops, "clear_runtime_caches", lambda targets: None)
    return boss, cfg


def local_spec():
    return EngineLaunchSpec("vllm", "vllm_core", [sys.executable, "-c", "import time;time.sleep(40)"],
                            env=os.environ.copy())


def start():
    return subprocess.Popen(local_spec().command, start_new_session=os.name != "nt")


@pytest.mark.parametrize("action", ["all", "selected", "uninstall", "changed-slot", "changed-pid", "empty"])
def test_same_binary_independent_jobs(lab, monkeypatch, tmp_path, action):
    boss, cfg = lab
    owned, external = start(), start()
    try:
        slot = service.ModelSlot("qa-model", local_spec(), {"id": "test", "name": "Qwen"}, "balanced")
        slot.proc = owned
        boss._slots[slot.slot_id] = slot
        monkeypatch.setattr(ops, "_scan_os_processes", lambda: [
            {"pid": p.pid, "name": "python", "cmdline": "python -m vllm.entrypoints --key DO-NOT-RETURN"}
            for p in [owned, external] if p.poll() is None])
        monkeypatch.setattr(ops, "_query_nvidia_compute_apps", lambda: {
            p.pid: {"name": "python", "vram_mib": 1024, "gpu_uuids": ["GPU-A"]}
            for p in [owned, external] if p.poll() is None})
        report = ops.list_gpu_and_ai_processes(boss)
        assert "DO-NOT-RETURN" not in str(report)
        by_pid = {row["pid"]: row for row in report["processes"]}
        assert by_pid[external.pid]["protected"] and not by_pid[external.pid]["slot_id"]
        assert by_pid[owned.pid]["killable"] and by_pid[owned.pid]["slot_id"] == "qa-model"
        if action == "all":
            result = ops.clear_vram_processes(supervisor=boss)
            assert result["killed_pids"] == [owned.pid]
            assert result["skipped_pids"] == [external.pid]
            assert result["freed_vram_mib"] == 0  # no measured change
        elif action == "selected":
            assert ops.clear_vram_processes([owned.pid], boss, slot_id="qa-model")["ok"]
        elif action == "uninstall":
            folder = tmp_path / "runtimes" / "vllm-venv"
            folder.mkdir(parents=True)
            ops.uninstall_runtime("vllm", cfg, boss)
            assert not folder.exists()
        else:
            with pytest.raises(ValueError):
                if action == "changed-slot":
                    ops.clear_vram_processes([owned.pid], boss, slot_id="expired")
                elif action == "changed-pid":
                    boss.eject(slot.slot_id, expected_pid=external.pid)
                else:
                    ops.clear_vram_processes([], boss)
            assert owned.poll() is None
        assert external.poll() is None
        if action in ("all", "selected", "uninstall"):
            assert owned.wait(timeout=4) is not None
            assert not boss.managed_slot_pids()
    finally:
        for child in (owned, external):
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)


def test_cancel_during_process_creation(lab, monkeypatch):
    boss, _ = lab
    monkeypatch.setattr(service, "resolve_launch_spec", lambda **kw: local_spec())
    original = subprocess.Popen
    spawned = []
    def create_and_cancel(*a, **kw):
        proc = original(*a, **kw)
        spawned.append(proc)
        boss.eject()
        return proc
    monkeypatch.setattr(service.subprocess, "Popen", create_and_cancel)
    try:
        state = boss.load({"name": "Test", "id": "test", "format": "gguf"}, gpu_ids="0")
        assert state["status"] == "idle"
        assert len(spawned) == 1 and spawned[0].wait(timeout=4) is not None
        assert spawned[0].stdout.closed
        assert not boss.managed_slot_pids()
    finally:
        for child in spawned:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=4)


def test_missing_instance_never_means_unload_all(lab, tmp_path):
    boss, cfg = lab
    folder = tmp_path / "runtimes" / "vllm-venv"
    folder.mkdir(parents=True)
    boss.status = lambda: {"slots": [{"engine_id": "vllm"}]}
    boss.eject = Mock()
    with pytest.raises(ValueError):
        ops.uninstall_runtime("vllm", cfg, boss)
    assert folder.exists()
    boss.eject.assert_not_called()


def test_uninstall_failure_preserves_runtime_and_custom_bin(lab, tmp_path):
    boss, cfg = lab
    folder = tmp_path / "runtimes" / "vllm-venv"
    folder.mkdir(parents=True)
    cfg.vllm_python = str(folder) + "-separate/python"
    store = Mock()
    boss.status = lambda: {"slots": [{"slot_id": "other", "engine_id": "vllm"}]}
    boss.eject = Mock()
    with pytest.raises(ValueError):
        ops.uninstall_runtime("vllm", cfg, boss, store, also_kill_processes=False)
    boss.eject.assert_not_called()
    with pytest.raises(ValueError):
        ops.uninstall_runtime("vllm", cfg, boss, store)
    assert folder.is_dir()
    boss.status = lambda: {"slots": []}
    assert ops.uninstall_runtime("vllm", cfg, boss, store)["ok"]
    assert not folder.exists()
    store.update.assert_not_called()

