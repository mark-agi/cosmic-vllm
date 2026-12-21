import os
import time
from pathlib import Path

import pytest

from cosmicvllm.engines.adapters import EngineLaunchSpec
from cosmicvllm.kernel_progress import kernel_progress, KernelProgress
from cosmicvllm.supervisor import ModelSlot, update_loading_health, update_kernel_progress


def fixture(root: Path, count: int = 3) -> tuple[Path, int]:
    d = root / "freetoken__ggml_710c5ab142848955"
    d.mkdir()
    (d / "build.ninja").write_text("".join(f"build cuda_{i}.o: compile_cuda src.cu\n" for i in range(count))
                                     + "build freetoken__ggml.so: link cuda_0.o\n")
    start = int(time.time()) - 100
    log = d / ".ninja_log"
    log.write_text("# ninja log v5\n"
                   f"2\t12000\t{(start - 3)*10**9}\tcuda_0.o\tx\n"
                   f"1\t7000\t{(start + 7)*10**9}\tcuda_1.o\ty\n"
                   f"1\t10000\t{(start + 10)*10**9}\tcuda_1.o\ty\n"
                   f"1\t10800\t{(start + 11)*10**9}\tother.so\tz\n"
                   "unstable\tincomplete\n")
    os.utime(log, (start + 11, start + 11))
    return log, start


def test_live_compilation_counts_each_target_once_and_excludes_prior_run_from_rate(tmp_path):
    _, start = fixture(tmp_path)
    snapshot = kernel_progress(str(tmp_path), start, start + 12)
    assert snapshot == KernelProgress(2, 3, start + 11, 30)
    slot = ModelSlot("a", EngineLaunchSpec("cosmic_turbo", "turbo_core", []), {}, "max_speed")
    slot.started_at = start
    for elapsed in (13, 26, 40):
        update_loading_health(slot, {"phase": "graph_capture"}, elapsed)
        update_kernel_progress(slot, snapshot)
        assert slot.timing.fields(elapsed)["load_remaining_s"] == 41 - elapsed
        assert slot.timing.fields(elapsed)["load_eta_source"] == "compile"
        assert "2 / 3" in slot.load_stage and slot.load_progress_pct < 100
    assert slot.timing.fields(45)["load_remaining_s"] is None
    assert slot.timing.fields(45)["load_eta_source"] == "overdue"
    assert not slot.verified_ready
    assert kernel_progress(str(tmp_path), start + 12, start + 14) is None


def test_link_and_http_probe_are_still_required(tmp_path):
    _, start = fixture(tmp_path, 2)
    snapshot = kernel_progress(str(tmp_path), start, start + 12)
    slot = ModelSlot("a", EngineLaunchSpec("cosmic_turbo", "turbo_core", []), {}, "max_speed")
    slot.started_at = start
    update_kernel_progress(slot, snapshot)
    assert slot.load_progress_pct == 95 and "预热" in slot.load_stage
    assert slot.status == "loading" and not slot.verified_ready


@pytest.mark.parametrize("kind", ["old", "empty", "link", "huge", "junk", "fifo", "future", "no-target"])
def test_warm_cache_untrusted_or_stale_files_are_ignored(tmp_path, kind):
    f, start = fixture(tmp_path)
    if kind == "old":
        os.utime(f, (start - 3, start - 3))
    elif kind == "empty":
        f.write_text("")
    elif kind == "link":
        f.rename(tmp_path / "log")
        f.symlink_to(tmp_path / "log")
    elif kind == "huge":
        with f.open("ab") as w:
            w.write(b"x" * (512 * 1024))
    elif kind == "junk":
        f.write_text("1\t10\t" + "9" * 4000 + "\tcuda_1.o\ty\n")
    elif kind == "fifo":
        f.unlink()
        os.mkfifo(f)
    elif kind == "future":
        os.utime(f, (start + 300, start + 300))
    elif kind == "no-target":
        f.with_name("build.ninja").write_text("phony")
    assert kernel_progress(str(tmp_path), start, start + 101) is None


def test_parallel_shims_do_not_predict_long_templates_at_shim_speed(tmp_path):
    log, start = fixture(tmp_path, 8)
    units = ["getrows", "mmid", "mmq", "mmvq", "mmq-instance-iq2", "mmq-instance-q4", "mmq-instance-nvfp4", "mmq-instance-q5"]
    log.with_name("build.ninja").write_text("".join(
        f"build cuda_{i}.o: compile_cuda /k/{unit}.cu\n" for i, unit in enumerate(units)))
    log.write_text("".join(f"1\t12001\t{(start + 12)*10**9}\tcuda_{i}.o\tx\n" for i in range(3)))
    os.utime(log, (start + 12, start + 12))
    snap = kernel_progress(str(tmp_path), start, start + 14)
    assert snap and snap.done == 3 and 180 < snap.seconds_left < 290


def test_missing_build_is_not_elapsed_history(tmp_path):
    from cosmicvllm.kernel_progress import needs_gguf_build
    from cosmicvllm.load_timing import LoadTiming

    cache = tmp_path / "tvm"
    assert not needs_gguf_build(None) and not needs_gguf_build("relative")
    assert needs_gguf_build(str(cache))
    d = cache / "freetoken__ggml_fixture"
    d.mkdir(parents=True)
    (d / "cuda_0.o").write_bytes(b"partial")
    lib = d / "freetoken__ggml.so"
    lib.symlink_to(d / "cuda_0.o")
    assert needs_gguf_build(str(cache))
    lib.unlink()
    lib.touch()
    assert needs_gguf_build(str(cache))
    lib.write_bytes(b"linked")
    assert not needs_gguf_build(str(cache))
    timing = LoadTiming("turbo_core", 1, cold_gguf=True)
    assert 700 < timing.fields(1)["load_remaining_s"] < 800
    timing.stage(20, "start capturing cuda graphs")
    assert timing.fields(20)["load_eta_source"] == "jit"
    spec = EngineLaunchSpec("cosmic_turbo", "turbo_core", [])
    slot = ModelSlot("a", spec, {"size_gib": 1}, "max_speed", timing=timing)
    update_loading_health(slot, {"phase": "warming_up"}, 20)
    assert "编译" in slot.load_stage and slot.load_progress_pct < 50
    update_kernel_progress(slot, KernelProgress(8, 31, slot.started_at + 50, 610))
    update_loading_health(slot, {"phase": "warmup"}, 52)
    update_kernel_progress(slot, KernelProgress(8, 31, slot.started_at + 50, 610))
    assert slot.timing.fields(52)["load_remaining_s"] == 608
    assert 35 < slot.load_progress_pct < 50 and "8 / 31" in slot.load_stage
    assert LoadTiming("turbo_core", 1, 39).fields(1)["load_remaining_s"] == 38


def test_stale_binary_does_not_hide_a_real_rebuild():
    slot = ModelSlot("mixed", EngineLaunchSpec("cosmic_turbo", "turbo_core", []), {}, "max_speed")
    slot.timing_key = "warm"
    slot.build_timing_key = "rebuild"
    update_loading_health(slot, {"phase": "warming_up"}, 42)
    assert slot.load_progress_pct == 90
    # A cached .so from another environment exists, but the new process is compiling.
    for done in (7, 7, 8, 30, 31):
        update_loading_health(slot, {"phase": "warming_up"}, 75)
        update_kernel_progress(slot, KernelProgress(done, 31, slot.started_at + 70, 555))
        assert slot.load_progress_pct == 20 + int(75 * done / 31)
        assert slot.timing_key == "rebuild"
        assert slot.timing.fields(75)["load_remaining_s"] == 550
        assert not slot.verified_ready and slot.status == "loading"
    assert "预热" in slot.load_stage


def test_unrelated_engine_or_ready_slot_keeps_load_history():
    for driver, status in (("standard", "loading"), ("turbo_core", "ready")):
        slot = ModelSlot("a", EngineLaunchSpec("x", driver, []), {}, "max_speed")
        slot.status = status
        slot.timing_key = "warm"
        slot.build_timing_key = "rebuild"
        update_kernel_progress(slot, KernelProgress(1, 31, slot.started_at + 11, 444))
        assert slot.timing_key == "warm" and slot.timing.source != "compile"


@pytest.mark.parametrize("state", ["live", "stale", "unrelated", "symlink", "empty", "finished", "future"])
def test_build_resume_waiting_for_first_new_object(tmp_path, state):
    log, start = fixture(tmp_path, 4)
    previous = start + 11
    start = previous + 20
    root = log.parent
    for i in (0, 1):
        (root / f"cuda_{i}.o").write_bytes(b"prior")
        os.utime(root / f"cuda_{i}.o", (previous, previous))
    target = {"unrelated": "other", "finished": "cuda_0"}.get(state, "cuda_2")
    pending = root / (target + ".o.d")
    pending.write_bytes(b"" if state == "empty" else b"active")
    stamp = start + {"stale": -1, "future": 1200}.get(state, 12)
    os.utime(pending, (stamp, stamp))
    if state == "symlink":
        pending.rename(root / "outside")
        pending.symlink_to(root / "outside")
    for elapsed in (17, 75):
        snap = kernel_progress(str(tmp_path), start, start + elapsed)
        if state != "live":
            assert snap is None
        else:
            assert snap and (snap.done, snap.total) == (2, 4)
            assert snap.last_write == stamp and snap.seconds_left == 380


def _linked_build(root: Path) -> tuple[Path, int]:
    log, start = fixture(root, 31)
    log.write_text("# ninja log v5\n" + "".join(
        f"1\t9000\t{(start - 100 + i)*10**9}\tcuda_{i}.o\told{i}\n" for i in range(31))
        + f"9000\t9400\t{(start - 60)*10**9}\tfreetoken__ggml.so\tlinked\n")
    lib = log.with_name("freetoken__ggml.so")
    lib.write_bytes(b"cached")
    for file in (log, lib):
        os.utime(file, (start - 60, start - 60))
    return log, start


def _append_output(log: Path, when: int, target: str, command: str) -> None:
    with log.open("a") as stream:
        stream.write(f"1\t9541\t{when*10**9}\t{target}\t{command}\n")
    os.utime(log, (when, when))


def test_new_nvcc_command_invalidates_old_objects_until_relinked(tmp_path):
    log, start = _linked_build(tmp_path)
    slot = ModelSlot("jit", EngineLaunchSpec("cosmic_turbo", "turbo_core", []), {}, "max_speed")
    slot.started_at = start
    # Same cache, same output names, different compiler path in Ninja's command hashes.
    for i in range(31):
        _append_output(log, start + 10 + i, f"cuda_{i}.o", f"new{i}")
        snap = kernel_progress(str(tmp_path), start, start + 11 + i)
        assert snap and (snap.done, snap.total) == (i + 1, 31)
        update_kernel_progress(slot, snap)
        if i < 30:
            assert "正在编译" in slot.load_stage and slot.load_progress_pct < 95
            assert snap.seconds_left > 20
    assert "已编译" in slot.load_stage and not slot.verified_ready
    _append_output(log, start + 42, "freetoken__ggml.so", "linked")
    assert kernel_progress(str(tmp_path), start + 45, start + 60) is None


def test_first_rebuild_dep_is_positive_evidence_but_touched_cache_is_not(tmp_path):
    from cosmicvllm.kernel_progress import needs_gguf_build

    log, start = _linked_build(tmp_path)
    assert not needs_gguf_build(str(tmp_path))
    os.utime(log.parent, (start + 1, start + 1))
    assert kernel_progress(str(tmp_path), start, start + 2) is None
    pending = log.with_name("cuda_1.o.d")
    pending.write_bytes(b"nvcc")
    os.utime(pending, (start + 3, start + 3))
    os.utime(log.parent, (start + 3, start + 3))
    for elapsed in (4, 8):
        assert kernel_progress(str(tmp_path), start, start + elapsed) == KernelProgress(0, 31, start + 3, 740)


def test_interrupted_rebuild_keeps_new_objects_but_excludes_prior_toolchain(tmp_path):
    log, start = _linked_build(tmp_path)
    for i in range(9):
        _append_output(log, start + 10 + i, f"cuda_{i}.o", f"new{i}")
    _append_output(log, start + 41, "cuda_9.o", "new9")
    snap = kernel_progress(str(tmp_path), start + 30, start + 45)
    assert snap and (snap.done, snap.total) == (10, 31)
    # A successful link is conclusive even if Ninja only needed a partial rebuild.
    _append_output(log, start + 43, "freetoken__ggml.so", "linked")
    finished = kernel_progress(str(tmp_path), start + 30, start + 45)
    assert finished and finished.done == finished.total == 31


def test_unlinked_history_distinguishes_a_retry_from_a_new_compiler(tmp_path):
    log, start = fixture(tmp_path, 4)
    _append_output(log, start + 12, "cuda_1.o", "y")
    same = kernel_progress(str(tmp_path), start, start + 13)
    assert same and same.done == 2
    _append_output(log, start + 14, "cuda_1.o", "new")
    _append_output(log, start + 15, "cuda_1.o", "new")
    new = kernel_progress(str(tmp_path), start, start + 16)
    assert new and new.done == 1
