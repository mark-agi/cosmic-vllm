from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from cosmicvllm import hardware_diagnostics
from cosmicvllm.api import create_app
from cosmicvllm.gpu_checks import GpuIsolationConflictError
from cosmicvllm.supervisor import RuntimeSupervisor


def _make_client(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "api_key": "",
                "api_keys": [],
                "cosmic_account": {
                    "logged_in": True,
                    "account_id": "test-user",
                    "username": "test-user",
                    "site": "cn",
                },
            }
        ),
        encoding="utf-8",
    )
    app = create_app(data_dir=tmp_path)
    return app, TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50103))


def test_r5_diagnostics_validation_conflict_and_force_isolate(tmp_path):
    _, client = _make_client(tmp_path)

    # Extra field rejected (extra="forbid")
    res_extra = client.post(
        "/api/system/diagnostics",
        json={"scope": "all", "volume": "data", "unexpected": True},
    )
    assert res_extra.status_code == 422

    # Invalid burn duration rejected
    res_bad_dur = client.post(
        "/api/system/diagnostics",
        json={"scope": "gpu", "gpu_burn_duration_s": 2},
    )
    assert res_bad_dur.status_code == 422

    # Invalid scope rejected on /api/system/diagnostics
    res_bad_scope = client.post("/api/system/diagnostics", json={"scope": "gpu_burn"})
    assert res_bad_scope.status_code == 422

    conflict_exc = GpuIsolationConflictError(
        "GPU 显存仍被占用",
        colliding_pids=[{"pid": 4321, "process_name": "python", "used_mib": 18432, "gpu_uuid": "GPU-12345678-1234-1234-1234-1234567890ab"}],
        colliding_slots=[{"slot_id": "slot-0", "model_id": "qwen3", "served_model_id": "qwen3"}],
        occupied_mib=18432,
    )

    with patch.object(
        hardware_diagnostics.HardwareDiagnostics,
        "start",
        side_effect=conflict_exc,
    ) as start_mock:
        res_409 = client.post(
            "/api/system/diagnostics",
            json={
                "scope": "all",
                "gpu_burn_duration_s": 45,
                "gpu_burn_isolated": True,
                "force_isolate": False,
            },
        )
    assert res_409.status_code == 409
    body = res_409.json()
    assert body["code"] == "GPU_ISOLATION_CONFLICT"
    assert body["colliding_pids"][0]["pid"] == 4321
    assert body["colliding_slots"][0]["slot_id"] == "slot-0"
    assert body["occupied_mib"] == 18432
    assert start_mock.call_args.kwargs["gpu_burn_duration_s"] == 45
    assert start_mock.call_args.kwargs["gpu_burn_isolated"] is True
    assert start_mock.call_args.kwargs["force_isolate"] is False
    assert start_mock.call_args.kwargs["supervisor"] is not None
    assert start_mock.call_args.kwargs["data_dir"] == tmp_path

    # force_isolate=True on /api/system/diagnostics/gpu succeeds
    with patch.object(
        hardware_diagnostics.HardwareDiagnostics,
        "start",
        return_value={"id": "job-gpu-1", "state": "running", "scope": "gpu_burn"},
    ) as gpu_mock, patch("cosmicvllm.api.get_hardware_snapshot", return_value={
        "is_apple_silicon": False,
        "gpus": [{"index": 0, "gpu_uuid": "GPU-12345678-1234-1234-1234-1234567890ab", "unified_memory": False, "compute_available": True}],
        "ram": {"total_gib": 64, "available_gib": 48},
    }):
        res_gpu = client.post(
            "/api/system/diagnostics/gpu",
            json={
                "scope": "gpu_burn",
                "gpu_uuid": "GPU-12345678-1234-1234-1234-1234567890ab",
                "confirmation": "run-single-gpu-load",
                "gpu_burn_duration_s": 120,
                "gpu_burn_isolated": True,
                "force_isolate": True,
            },
        )
    assert res_gpu.status_code == 200
    assert res_gpu.json()["id"] == "job-gpu-1"
    assert gpu_mock.call_args.kwargs["gpu_burn_duration_s"] == 120
    assert gpu_mock.call_args.kwargs["force_isolate"] is True


def test_r5_diagnostics_latest_and_local_ai_report_503_and_reload(tmp_path):
    _, client = _make_client(tmp_path)

    # Persist sanitized latest snapshot
    hardware_diagnostics.persist_latest_telemetry(
        {
            "job_id": "job-xyz",
            "state": "completed",
            "scope": "all",
            "prior_model_id": "qwen3-8b",
            "gpus": [{"gpu_index": 0, "peak_watts": 310, "peak_core_c": 68, "gflops": 42000}],
            "stages": {
                "dcgm": {"status": "passed", "summary": "DCGM 诊断通过"},
                "gpu_burn": {"status": "passed", "summary": "GPU Burn 通过"},
            },
        },
        tmp_path,
    )

    latest_res = client.get("/api/system/diagnostics/latest")
    assert latest_res.status_code == 200
    latest_doc = latest_res.json()
    assert latest_doc["available"] is True
    assert latest_doc["telemetry"]["job_id"] == "job-xyz"
    assert latest_doc["telemetry"]["prior_model_id"] == "qwen3-8b"

    # Without ready local slot, POST /api/system/diagnostics/report -> 503 LOCAL_MODEL_REQUIRED
    with patch.object(RuntimeSupervisor, "ready_slots", return_value=[]):
        res_503 = client.post("/api/system/diagnostics/report", json={"job_id": "job-xyz"})
    assert res_503.status_code == 503
    err = res_503.json()
    assert err["code"] == "LOCAL_MODEL_REQUIRED"
    assert err["prior_model_id"] == "qwen3-8b"

    # With ready local slot, loopback completion generates grounded local report
    ready_slot = {
        "slot_id": "slot-0",
        "ready": True,
        "port": 18080,
        "backend_url": "http://127.0.0.1:18080",
        "model_id": "qwen3-8b",
        "served_model_id": "qwen3-8b",
        "engine_id": "cosmic_turbo",
        "engine_label": "Cosmic 极速引擎",
    }
    mock_http_resp = MagicMock()
    mock_http_resp.status_code = 200
    mock_http_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "## 综合健康结论\n本次五阶段硬件自检全部通过。GPU 0 峰值功耗 310W、核心峰值温度 68°C、算力 42000 GFLOPS，无异常降频或报错。"
                }
            }
        ]
    }

    with patch.object(RuntimeSupervisor, "ready_slots", return_value=[ready_slot]), patch(
        "cosmicvllm.diagnostic_report.httpx.Client"
    ) as client_cls:
        sync_client = MagicMock()
        sync_client.post.return_value = mock_http_resp
        client_cls.return_value.__enter__.return_value = sync_client
        client_cls.return_value.__exit__.return_value = False

        res_ok = client.post("/api/system/diagnostics/report", json={"job_id": "job-xyz"})

    assert res_ok.status_code == 200
    data = res_ok.json()
    assert data["local_only"] is True
    assert data["model_id"] == "qwen3-8b"
    assert "68°C" in data["report_markdown"]
    called_url = sync_client.post.call_args.args[0]
    assert called_url == "http://127.0.0.1:18080/v1/chat/completions"

    # auto_load_model_id triggers local reload when no slot is ready
    fake_hw = {"is_apple_silicon": True, "gpus": [], "ram": {"total_gib": 32, "available_gib": 24}}
    fake_lib = [{"id": "qwen3-8b", "name": "qwen3-8b", "path": "/tmp/qwen3.gguf", "complete_shards": True}]
    load_state = {"loaded": False}

    def _fake_load(*args, **kwargs):
        load_state["loaded"] = True
        return ready_slot

    def _ready_slots_dynamic():
        return [ready_slot] if load_state["loaded"] else []

    with patch.object(
        RuntimeSupervisor,
        "ready_slots",
        side_effect=_ready_slots_dynamic,
    ), patch("cosmicvllm.api.get_hardware_snapshot", return_value=fake_hw), patch(
        "cosmicvllm.api.scan_library_with_index", return_value={"models": fake_lib, "model_dirs": []}
    ), patch.object(
        RuntimeSupervisor, "load", side_effect=_fake_load
    ) as load_mock, patch(
        "cosmicvllm.diagnostic_report.httpx.Client"
    ) as client_cls:
        sync_client = MagicMock()
        sync_client.post.return_value = mock_http_resp
        client_cls.return_value.__enter__.return_value = sync_client
        client_cls.return_value.__exit__.return_value = False

        res_reload = client.post(
            "/api/system/diagnostics/report",
            json={"job_id": "job-xyz", "auto_load_model_id": "qwen3-8b"},
        )

    assert res_reload.status_code == 200
    assert load_mock.called


def test_r5_benchmark_suite_debranded(tmp_path):
    _, client = _make_client(tmp_path)

    fake_suite_result = {
        "ok": True,
        "mode": "real",
        "rows": [
            {
                "engine_id": "cosmic_turbo",
                "mode": "max_speed",
                "mode_label": "速度模式",
                "engine_label": "Cosmic 极速引擎",
                "ttft_ms": 145.0,
                "decode_tps": 82.4,
            }
        ],
        "summary": "llama.cpp 与 FreeToken 对比已完成：速度模式 Cosmic 极速引擎领先。",
        "error": "",
    }
    with patch("cosmicvllm.benchmarks.BenchmarkSuiteRunner.run_suite", return_value=fake_suite_result):
        res = client.post(
            "/api/runtime/benchmark/suite",
            json={"model_id": "qwen3-8b", "engines": ["cosmic_turbo", "standard"]},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert "llama.cpp" not in body["summary"]
    assert "FreeToken" not in body["summary"]
    assert "Cosmic 原生推理核" in body["summary"]


def test_r5_plugins_eleven_tools_and_debranded_addons(tmp_path):
    _, client = _make_client(tmp_path)

    res = client.get("/api/plugins?edition=linux")
    assert res.status_code == 200
    payload = res.json()

    # No third-party "Volta Forever" string in addon metadata
    raw_addons = json.dumps(payload.get("addons", []), ensure_ascii=False)
    assert "Volta Forever" not in raw_addons

    # 11 canonical tools present with unified schema
    tools = [t for t in payload.get("companion_tools", []) if not t.get("legacy_alias")]
    ids = {t["id"] for t in tools}
    expected_11 = {
        "dcgm",
        "gpu_burn",
        "todesk",
        "tailscale",
        "cosmic",
        "chatgpt",
        "codex",
        "cc_switch",
        "claude_code",
        "antigravity",
        "open_codex",
    }
    assert expected_11.issubset(ids)
    required_keys = {
        "id",
        "name",
        "installed",
        "version",
        "binary",
        "status_label",
        "can_auto_install",
        "install_method",
        "download_url",
        "platform_supported",
    }
    for t in tools:
        assert required_keys.issubset(t.keys()), f"missing schema keys on {t['id']}"

    with patch(
        "cosmicvllm.api.install_companion_tool",
        return_value={"ok": True, "message": "已触发安装", "open_url": "https://tailscale.com/download"},
    ) as install_mock:
        res_install = client.post(
            "/api/plugins/companion-install",
            json={"addon_id": "tailscale", "edition": "linux"},
        )
    assert res_install.status_code == 200
    assert res_install.json()["ok"] is True
    assert install_mock.call_args.args[0] == "tailscale"


def test_r5_download_groups_and_retry_wiring(tmp_path):
    _, client = _make_client(tmp_path)

    fake_group = {
        "group_id": "grp-001",
        "source": "modelscope",
        "repo_id": "Qwen/Qwen3-32B-GGUF",
        "status": "downloading",
        "total_shards": 2,
        "completed_shards": 1,
        "tasks": [
            {"id": "t1", "group_id": "grp-001", "filename": "qwen-00001-of-00002.gguf", "status": "completed"},
            {"id": "t2", "group_id": "grp-001", "filename": "qwen-00002-of-00002.gguf", "status": "failed"},
        ],
    }

    shard_files = [
        {"download_url": "https://example.com/qwen-00001-of-00002.gguf", "name": "qwen-00001-of-00002.gguf", "size_bytes": 1000},
        {"download_url": "https://example.com/qwen-00002-of-00002.gguf", "name": "qwen-00002-of-00002.gguf", "size_bytes": 1000},
    ]

    with patch("cosmicvllm.api.list_modelscope_files", return_value={"files": shard_files}), patch(
        "cosmicvllm.api.pick_recommended_file", return_value=shard_files
    ), patch("cosmicvllm.downloads.DownloadManager.start_group", return_value=fake_group) as sg_mock:
        res_quick = client.post(
            "/api/hub/quick-download",
            json={
                "source": "modelscope",
                "repo_id": "Qwen/Qwen3-32B-GGUF",
            },
        )
    assert res_quick.status_code == 200
    assert res_quick.json()["group"]["group_id"] == "grp-001"
    assert sg_mock.called

    with patch("cosmicvllm.downloads.DownloadManager.start_group", return_value=fake_group) as sg_direct:
        res_grp_create = client.post(
            "/api/downloads/groups",
            json={
                "source": "modelscope",
                "repo_id": "Qwen/Qwen3-32B-GGUF",
                "files": shard_files,
            },
        )
    assert res_grp_create.status_code == 200
    assert res_grp_create.json()["group_id"] == "grp-001"
    assert sg_direct.called

    with patch("cosmicvllm.downloads.DownloadManager.list_groups", return_value=[fake_group]):
        res_list = client.get("/api/downloads/groups")
    assert res_list.status_code == 200
    assert res_list.json()["groups"][0]["group_id"] == "grp-001"

    with patch("cosmicvllm.downloads.DownloadManager.get_group", return_value=fake_group):
        res_get = client.get("/api/downloads/groups/grp-001")
    assert res_get.status_code == 200
    assert res_get.json()["total_shards"] == 2

    with patch("cosmicvllm.downloads.DownloadManager.retry_group", return_value={"group_id": "grp-001", "retried": 1}) as retry_mock:
        res_retry = client.post("/api/downloads/groups/grp-001/retry")
    assert res_retry.status_code == 200
    assert res_retry.json()["retried"] == 1
    assert retry_mock.call_args.args[0] == "grp-001"


def test_r5_debranding_and_compatibility_contracts(tmp_path):
    _, client = _make_client(tmp_path)

    # /api/health.product remains CosmicVLLM
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["product"] == "CosmicVLLM"

    # /v1/models accepts native_cuda_core / Cosmic 原生推理核 for cosmic_direct_answer
    ready = [
        {
            "served_model_id": "Qwen3.6-35B-A3B-UD-Q4_K_XL",
            "engine_id": "standard",
            "backend_name": "Cosmic 原生推理核",
            "backend_driver": "native_cuda_core",
            "slot_id": "0",
        }
    ]
    with patch.object(RuntimeSupervisor, "ready_slots", return_value=ready):
        v1 = client.get("/v1/models")
    assert v1.status_code == 200
    row = v1.json()["data"][0]
    assert row["cosmic_direct_answer"] is True
    assert row["owned_by"] == "cosmicvllm:standard"

    # /api/runtime/status scrubs third-party text while keeping internal engine_id
    dirty_status = {
        "running": True,
        "ready": True,
        "engine_id": "cosmic_turbo",
        "backend_driver": "native_cuda_core",
        "backend_display": "FreeToken",
        "engine_label": "Strata",
        "summary": "已由 FreeToken + llama.cpp 启动",
        "warning": "KTransformers 回退警告",
        "error": "",
    }
    with patch.object(RuntimeSupervisor, "status", return_value=dirty_status):
        rt = client.get("/api/runtime/status")
    assert rt.status_code == 200
    rt_json = rt.json()
    assert rt_json["engine_id"] == "cosmic_turbo"
    assert rt_json["backend_driver"] == "native_cuda_core"
    for key in ("backend_display", "engine_label", "summary", "warning"):
        val = str(rt_json.get(key, ""))
        for forbidden in ("FreeToken", "Strata", "llama.cpp", "KTransformers"):
            assert forbidden not in val

    # /api/addons, /api/system/processes, /api/library (quant) are scrubbed
    addons_res = client.get("/api/addons?edition=linux")
    assert addons_res.status_code == 200
    assert "Volta Forever" not in json.dumps(addons_res.json(), ensure_ascii=False)

    dirty_proc = {
        "gpus": [],
        "processes": [{"pid": 999, "label": "llama-server worker", "summary": "FreeToken runner"}],
    }
    dirty_runtimes = [{"id": "std", "name": "llama.cpp", "summary": "Strata runtime"}]
    with patch("cosmicvllm.api.list_gpu_and_ai_processes", return_value=dirty_proc), patch(
        "cosmicvllm.api.list_installed_runtimes", return_value=dirty_runtimes
    ):
        proc_res = client.get("/api/system/processes")
    assert proc_res.status_code == 200
    proc_dump = json.dumps(proc_res.json(), ensure_ascii=False)
    for forbidden in ("FreeToken", "Strata", "llama.cpp", "llama-server"):
        assert forbidden not in proc_dump

    dirty_models = [
        {
            "id": "m1",
            "name": "Qwen3-8B",
            "path": "/tmp/qwen3",
            "quant": "Q4_K_M · TurboQuant · MLX",
            "summary": "KTransformers loaded",
        }
    ]
    with patch("cosmicvllm.api.scan_library_with_index", return_value={"models": dirty_models, "model_dirs": []}):
        lib_res = client.get("/api/library")
    assert lib_res.status_code == 200
    lib_dump = json.dumps(lib_res.json(), ensure_ascii=False)
    for forbidden in ("TurboQuant", "MLX", "KTransformers"):
        assert forbidden not in lib_dump
    assert "Cosmic KV 压缩" in lib_res.json()["models"][0]["quant"]

