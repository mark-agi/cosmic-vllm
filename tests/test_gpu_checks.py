"""No GPU work. Only the process-lifecycle tests launch benign local Python children."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import Mock

import pytest

from cosmicvllm import gpu_checks as checks


GPU = "GPU-12345678-1111-2222-3333-abcdef123456"
OTHER = "GPU-99999999-1111-2222-3333-abcdef123456"
CARD = f"7, {GPU}, Tesla V100-SXM2-32GB, 33, 0, 32768, 31632, [N/A], Default"
BURN = """Burning for 10 seconds.
30.0%  proc'd: 30 (9000 Gflop/s)   errors: 0   temps: 50 C
100.0%  proc'd: 120 (9500 Gflop/s)   errors: 0   temps: 56 C
Killing processes with SIGTERM (soft kill)
Initialized device 0 with 32768 MB of memory (31020 MB available, using 1280 MB of it), using FLOATS
Results are 268435456 bytes each, thus performing 3 iterations
done
Tested 1 GPUs:
 GPU 0: OK
"""


def dcgm():
    def test(name):
        return {"name": name, "test_summary": {"status": "Pass"}, "results": [
            {"entity_group": "GPU", "entity_group_id": 1, "entity_id": 4, "status": "Pass"}
        ]}
    return {"DCGM Diagnostic": {"test_categories": [
        {"category": "Deployment", "tests": [test("software")]},
        {"category": "Hardware", "tests": [test("memory"), test("diagnostic")]},
    ]}}


@pytest.fixture
def launch(monkeypatch, tmp_path):
    monkeypatch.setattr(checks.platform, "system", lambda: "Linux")
    monkeypatch.setattr(checks.platform, "machine", lambda: "x86_64")
    for name in ("getuid", "geteuid"):
        monkeypatch.setattr(os, name, lambda: 1000, raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(checks, "_linux_available", lambda: 2 * 1024**3)
    monkeypatch.setattr(checks.addons, "verified_burn_dir", lambda root: root / "gpu-burn")
    monkeypatch.setattr(checks.addons, "dcgm_gpu_ids", lambda: {OTHER: 7, GPU: 4})
    monkeypatch.setattr(checks, "_query", Mock(side_effect=[CARD, ""]))
    execute = Mock(return_value=(0, BURN))
    monkeypatch.setattr(checks, "_execute", execute)
    return execute


def run(key="gpu_burn", uuid=GPU):
    return checks.run_check(key, threading.Event(), Path("/private"), uuid)


def test_burn_bound_to_one_card_and_minimal_result(launch):
    result = run()
    args, cwd, uuid, _, timeout = launch.call_args.args
    assert (cwd, uuid, timeout) == (Path("/private/gpu-burn"), GPU, 30)
    assert args == [str(cwd / "gpu_burn"), "-i", "0", "-m", "1280", "-stts", "2", "10"]
    assert result["status"] == "passed"
    assert set(result) == {"summary", "detail", "status", "metrics"}
    assert any(m["value"] == "120" for m in result["metrics"])
    assert GPU not in str(result) and "private" not in str(result)


@pytest.mark.parametrize("key,uuid", [("all", GPU), ("", GPU), ("dcgm", GPU[:14]), ("gpu_burn", ""),
                                      ("gpu_burn", GPU + "," + OTHER), ("gpu_burn", "-h")])
def test_unknown_or_ambiguous_selection_never_probes(launch, key, uuid):
    assert run(key, uuid)["status"] == "skipped"
    checks._query.assert_not_called()
    launch.assert_not_called()


@pytest.mark.parametrize("line,process", [
    (CARD, "102, " + GPU), (CARD, "unexpected output"), (CARD.replace(GPU, OTHER), ""),
    (CARD.replace("33,", "70,"), ""), (CARD.replace("33,", "N/A,"), ""), (CARD + "\n" + CARD, ""),
    (CARD.replace("31632", "2299"), ""), (CARD.replace("33, 0", "33, 10"), ""),
    (CARD.replace("Default", "Prohibited"), ""), (CARD.replace("[N/A]", "Enabled"), ""),
])
def test_busy_unknown_hot_or_wrong_card(launch, line, process):
    checks._query.side_effect = [line, process]
    assert run()["status"] == "skipped"
    launch.assert_not_called()


def test_host_memory_required(launch, monkeypatch):
    monkeypatch.setattr(checks, "_linux_available", lambda: 512 * 1024**2)
    assert run()["status"] == "skipped"
    launch.assert_not_called()


def test_no_unverified_binary_or_hidden_card(launch, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", OTHER)
    assert run()["status"] == "skipped"
    monkeypatch.setattr(checks.addons, "verified_burn_dir", lambda root: None)
    assert run()["status"] == "skipped"
    launch.assert_not_called()


@pytest.mark.parametrize("old,new,status", [
    ("errors: 0", "errors: 3", "failed"), ("GPU 0: OK", "GPU 0: FAULTY", "failed"),
    ("100.0%", "90.0%", "warning"), ("120 ", "0 ", "warning"), ("Tested 1", "Tested 2", "warning"),
    ("3 iterations", "1 iterations", "warning"), ("GPU 0: OK", "", "warning"),
    ("30 (", "-1 (", "warning"), ("1280 MB", "768 MB", "warning"),
    ("120 (", "6 (", "warning"), ("120 (", "131 (", "warning"), ("10 seconds", "60 seconds", "warning"),
])
def test_burn_requires_complete_comparisons(old, new, status):
    assert checks._burn_result(0, BURN.replace(old, new, 1))["status"] == status
    assert checks._burn_result(1, BURN)["status"] == "warning"


def test_dcgm_matches_uuid_not_cuda_ordinal(launch):
    launch.return_value = 0, json.dumps(dcgm())
    assert run("dcgm")["status"] == "passed"
    args, cwd, uuid, _, deadline = launch.call_args.args
    assert (uuid, cwd, deadline) == (GPU, Path("/"), 125)
    assert args[args.index("-i") + 1] == "gpu:4"
    assert args[args.index("-r") + 1] == "memory,diagnostic"
    assert "--enable-heartbeat" in args and "-j" in args and "diagnostic.test_duration=30" in args
    assert args[args.index("-t") + 1] == "120"


@pytest.mark.parametrize("ids", [{GPU: 4, OTHER: 4}, {OTHER: 7}, {GPU: -1}, {GPU: True}])
def test_dcgm_ambiguous_or_missing_id(launch, monkeypatch, ids):
    monkeypatch.setattr(checks.addons, "dcgm_gpu_ids", lambda: ids)
    assert run("dcgm")["status"] == "skipped"
    launch.assert_not_called()


def test_dcgm_needs_majority_of_memory(launch):
    checks._query.side_effect = [CARD.replace("31632", "27000"), ""]
    assert run("dcgm")["status"] == "skipped"
    launch.assert_not_called()


@pytest.mark.parametrize("model", ["NVIDIA GeForce RTX 4070", "Quadro RTX 6000", "Unknown model"])
def test_software_only_never_claims_memory_or_core(launch, model):
    checks._query.side_effect = [CARD.replace("Tesla V100-SXM2-32GB", model), ""]
    doc = dcgm()
    doc["DCGM Diagnostic"]["test_categories"].pop()
    launch.return_value = 0, json.dumps(doc)
    answer = run("dcgm")
    assert answer["status"] == "skipped" and "未测显存和核心" in answer["detail"]
    args = launch.call_args.args[0]
    assert args[args.index("-r") + 1] == "1" and "-p" not in args
    assert checks._dcgm_result(0, json.dumps(doc), 4, True)["status"] != "passed"


@pytest.mark.parametrize("problem", ["missing", "skipped", "global", "warn", "other", "duplicate", "summary",
                                      "failed", "ambiguous", "exit", "truncated", "cpu", "detail", "group", "overall"])
def test_dcgm_rejects_incomplete_results_and_omits_raw_logs(problem):
    doc = dcgm()
    tests = doc["DCGM Diagnostic"]["test_categories"][1]["tests"]
    row = tests[0]["results"][0]
    if problem == "missing":
        tests.pop()
    if problem == "skipped":
        row["status"] = "Skip"
    if problem == "global":
        doc["DCGM Diagnostic"]["runtime_error"] = "/private/error"
    if problem == "warn":
        row["warnings"] = [{"warning": "/private/error"}]
    if problem == "other":
        row["entity_id"] = 7
    if problem == "duplicate":
        tests.append(tests[0])
    if problem == "summary":
        tests[1]["test_summary"]["status"] = "Warn"
    if problem == "failed":
        row["status"] = "Fail"
    if problem == "ambiguous":
        tests[0]["results"].append(row)
    if problem == "group":
        row["entity_group_id"] = 7
    if problem == "overall":
        doc["Overall Result"] = "Fail"
    if problem == "cpu":
        row["entity_group"] = "CPU"
    if problem == "detail":
        del tests[1]["results"]
    text = json.dumps(doc) if problem != "truncated" else '{"secret":"/private/error'
    result = checks._dcgm_result(int(problem == "exit"), text, 4, True)
    assert result["status"] == ("failed" if problem == "failed" else "warning")
    assert "private" not in str(result)


def test_cancel_before_execution(launch):
    cancel = threading.Event()
    cancel.set()
    assert checks.run_check("dcgm", cancel, Path("/"), GPU)["status"] == "cancelled"
    launch.assert_not_called()
    checks._query.assert_not_called()


def test_driver_failure_does_not_leak(launch):
    checks._query.side_effect = OSError("/private/username")
    answer = run()
    assert answer["status"] == "warning" and "username" not in str(answer)
    launch.assert_not_called()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_execute_scopes_cuda_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SHOULD_NOT_LEAK", "private")
    code, text = checks._execute([sys.executable, "-B", "-c",
                                  "import os; print(os.getenv('CUDA_VISIBLE_DEVICES'),"
                                  "os.getenv('CUDA_DEVICE_ORDER'),os.getenv('SHOULD_NOT_LEAK'))"],
                                 tmp_path, GPU, threading.Event(), 3)
    assert not code and text.strip() == f"{GPU} PCI_BUS_ID None"


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
@pytest.mark.parametrize("mode", ["timeout", "cancel", "heat", "output"])
def test_stop_reaps_own_process_group(monkeypatch, tmp_path, mode):
    real_popen = subprocess.Popen
    children = []

    def start(*args, **kw):
        child = real_popen(*args, **kw)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", start)
    monkeypatch.setattr(checks, "_query", lambda *a: GPU + ", 82")
    cancel = threading.Event()
    if mode == "cancel":
        threading.Timer(0.1, cancel.set).start()
    command = "import time; time.sleep(20)"
    if mode == "output":
        command = "print('A' * 2200000)"
    with pytest.raises(checks._Stop) as ex:
        checks._execute([sys.executable, "-B", "-c", command], tmp_path, GPU, cancel,
                        0.15 if mode == "timeout" else 4)
    assert ex.value.result["status"] == ("cancelled" if mode == "cancel" else "warning")
    assert children[0].poll() is not None
    with pytest.raises(ProcessLookupError):
        os.killpg(children[0].pid, 0)
