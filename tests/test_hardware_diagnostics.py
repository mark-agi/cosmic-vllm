"""In-process API and worker contracts. No hardware, network or desktop operations."""

import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from cosmicvllm import api, diagnostic_probes, hardware_diagnostics as jobs


URL = "/api/system/diagnostics"
ROUTE = {"x-cosmic-tunnel-prefix": "/vllm-tunnel/diagnostics-test"}
KEY = {"x-api-key": "qa-local-key"}
ACCOUNT = {"logged_in": True, "account_id": "qa-local-user", "username": "same-name", "site": "cn",
           "session_id": "qa-private-session", "logged_in_at": 21, "access_token": "qa-private-token"}


def report(status="passed"):
    return {"status": status, "summary": "模拟检测", "detail": "仅供测试", "metrics": [{"label": "结果", "value": "1"}]}


def wait_for(fetch, expected="completed"):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        state = fetch()
        if state["state"] not in {"running", "stopping"}:
            assert state["state"] == expected, state
            assert state["current"] is None
            return state
        time.sleep(0.005)
    pytest.fail(f"Timed out waiting for {expected}")


@pytest.fixture
def probes(monkeypatch):
    from cosmicvllm import gpu_checks, psu_stress
    monkeypatch.setattr(jobs, "platform", SimpleNamespace(system=lambda: "Linux"))
    psu_mock = Mock(return_value=report())
    gpu_mock = Mock(return_value=report("skipped"))
    monkeypatch.setattr(psu_stress, "psu_stress_check", psu_mock)
    monkeypatch.setattr(gpu_checks, "run_check", gpu_mock)
    monkeypatch.setattr(gpu_checks, "run_multi_gpu_check", gpu_mock)
    fake = SimpleNamespace(
        cpu_check=Mock(return_value=report()), memory_check=Mock(return_value=report()),
        disk_check=Mock(return_value=report()), _local_directory=Mock(return_value=True),
        read_health=Mock(return_value={"board": report(), "disk": report()}),
    )
    for name, value in vars(fake).items():
        monkeypatch.setattr(jobs, name, value)
    fake.psu_stress_check = psu_mock
    fake.gpu_check = gpu_mock
    return fake


@pytest.fixture
def app(tmp_path, monkeypatch, probes):
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **kw: {"gpus": [], "ram": {}})
    config = {
        "cosmic_account": ACCOUNT, "api_key": KEY["x-api-key"], "dashboard_pin": "012397",
        "tunnel_enabled": False, "auto_bind_cloud": False, "download_dir": str(tmp_path / "models"),
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    # Do not start the background channel or rely on a network listener.
    return api.create_app(data_dir=tmp_path)


def local(app):
    return TestClient(app, client=("127.0.0.1", 4501))


def blocked(probe):
    entered, release = threading.Event(), threading.Event()

    def run(cancel):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("test timed out")
        return report("cancelled" if cancel.is_set() else "passed")

    probe.side_effect = run
    return entered, release


def assert_denied(client, code, job_id, headers=None):
    for method, path in (("GET", URL), ("POST", URL), ("POST", f"{URL}/{job_id}/stop")):
        response = client.request(method, path, headers=headers, **({"json": {}} if path == URL and method == "POST" else {}))
        assert response.status_code == code, response.text
        assert job_id not in response.text


def test_login_required_before_reading_starting_or_stopping(app, probes):
    client = local(app)
    app.state.owner_channel.store.update({"cosmic_account": {}})
    assert_denied(client, 401, "not-a-job", KEY)
    assert not any(probe.called for probe in vars(probes).values())


@pytest.mark.parametrize("lan", [True, False])
def test_running_job_invisible_even_to_unlocked_remote_or_deployment_key(app, probes, lan):
    client = local(app)
    entered, release = blocked(probes.cpu_check)
    job_id = client.post(URL, json={}).json()["id"]
    try:
        assert entered.wait(2)
        remote = TestClient(app, base_url="https://dashboard.test", client=("192.0.2.20", 5500)) if lan else local(app)
        route = {} if lan else ROUTE
        assert remote.get("/api/hardware", headers={**route, **KEY}).status_code == 200
        assert_denied(remote, 401, job_id, route)
        assert_denied(remote, 401, job_id, {**route, **KEY})
        auth = remote.post("/api/account/remote-unlock", json={"pin": "012397"}, headers=route)
        assert auth.status_code == 200
        unlocked = {**route, "cookie": "cvllm_remote_session=" + auth.cookies["cvllm_remote_session"]}
        assert remote.get("/api/runtime/status", headers=unlocked).status_code == 200
        assert_denied(remote, 403, job_id, unlocked)
        assert_denied(remote, 403, job_id, {**unlocked, **KEY})
        assert client.get(URL).json()["state"] == "running"
    finally:
        release.set()
    wait_for(lambda: client.get(URL).json())
    assert probes.cpu_check.call_count == 1


@pytest.mark.parametrize("body", [
    {"scope": "disk", "path": "/tmp/untrusted"}, {"scope": "disk", "directory": "C:/other"},
    {"volume": "//server/share"}, {"volume": "../other"}, {"scope": "health"},
    {"scope": "cpu", "seconds": 999}, {"scope": "all", "command": "untrusted"},
])
def test_only_scopes_and_volume_aliases(app, probes, body):
    client = local(app)
    assert client.post(URL, json=body).status_code == 422
    assert client.get(URL).json() == {"state": "idle"}
    assert not any(probe.called for probe in vars(probes).values())


@pytest.mark.parametrize("volume", ["models", "data"])
def test_restore_during_and_after_run_coalesces_health_and_uses_configured_folder(app, probes, tmp_path, volume):
    entered, release = blocked(probes.cpu_check)
    first = local(app)
    assert first.get(URL).json() == {"state": "idle"}
    response = first.post(URL, json={"volume": volume})
    assert response.status_code == 200
    start = response.json()
    second = local(app)
    try:
        assert entered.wait(2)
        assert start["steps"] == ["dcgm", "gpu_burn", "memory", "cpu", "psu", "health", "disk", "board"]
        assert start["state"] == "running" and start["current"] in ("dcgm", "cpu")
        assert second.get(URL).json()["id"] == start["id"]
        assert second.post(URL, json={"scope": "disk"}).status_code == 409
    finally:
        release.set()
    finished = wait_for(lambda: second.get(URL).json())
    assert [r["key"] for r in finished["results"]] == start["steps"]
    assert all(
        r["elapsed_ms"] >= 0
        and (r["status"] == "skipped" if r["key"] in ("dcgm", "gpu_burn") else r["status"] == "passed")
        for r in finished["results"]
    )
    probes.read_health.assert_called_once_with()
    assert probes.disk_check.call_args.args[1] == (tmp_path / "models" if volume == "models" else tmp_path)
    saved = local(app).get(URL)
    assert "no-store" in saved.headers["cache-control"] and saved.json() == finished
    assert all(private not in saved.text for private in (tmp_path.name, ACCOUNT["session_id"],
                                                         ACCOUNT["account_id"], ACCOUNT["access_token"]))


def test_stop_is_idempotent_while_stopping_stale_id_cannot_interrupt_next_job(app, probes):
    client = local(app)
    old = client.post(URL, json={"scope": "board"}).json()
    assert old["steps"] == ["board"]
    wait_for(lambda: client.get(URL).json())
    entered, release = blocked(probes.cpu_check)
    new = client.post(URL, json={}).json()
    try:
        assert entered.wait(2) and old["id"] != new["id"]
        assert client.post(f"{URL}/{old['id']}/stop").status_code == 404
        assert client.get(URL).json()["state"] == "running"
        for _ in range(2):
            assert client.post(f"{URL}/{new['id']}/stop").json()["state"] == "stopping"
        assert client.post(URL, json={}).status_code == 409
    finally:
        release.set()
    done = wait_for(lambda: client.get(URL).json(), "cancelled")
    assert all(r["key"] in ("dcgm", "gpu_burn", "memory") for r in done["results"])
    assert not probes.psu_stress_check.called and not probes.disk_check.called
    probes.read_health.assert_called_once_with()
    assert client.post(URL, json={"scope": "memory"}).status_code == 200
    assert wait_for(lambda: client.get(URL).json())["steps"] == ["memory"]


@pytest.mark.parametrize("change", [
    {"site": "global"}, {"account_id": "other"}, {"session_id": "new-session"}, {"logged_in_at": 44},
])
def test_owner_change_hides_results_and_prevents_cancellation(app, probes, change):
    client = local(app)
    store = app.state.owner_channel.store
    entered, release = blocked(probes.cpu_check)
    job = client.post(URL, json={"scope": "cpu"}).json()
    try:
        assert entered.wait(2)
        store.update({"cosmic_account": {**ACCOUNT, **change}})
        assert client.get(URL).json() == {"state": "idle"}
        assert client.post(f"{URL}/{job['id']}/stop").status_code == 404
        assert client.post(URL, json={}).status_code == 409
    finally:
        release.set()
    store.update({"cosmic_account": dict(ACCOUNT)})
    wait_for(lambda: client.get(URL).json())
    store.update({"cosmic_account": {**ACCOUNT, **change}})
    assert client.get(URL).json() == {"state": "idle"}


def test_one_winner_for_competing_starts_and_shutdown_stops_followup_steps(tmp_path, probes):
    instance = jobs.HardwareDiagnostics()
    entered, release = blocked(probes.cpu_check)
    count = 8
    gate = threading.Barrier(count)

    def issue(index):
        gate.wait(3)
        return instance.start(index, "all", "data", tmp_path)

    try:
        with ThreadPoolExecutor(max_workers=count) as pool:
            starts = list(pool.map(issue, range(count)))
        assert entered.wait(2)
        winner, = [i for i, job in enumerate(starts) if job]
        starts[winner]["steps"].clear()
        snapshot = instance.snapshot(winner)
        assert snapshot["steps"][0] == "dcgm"
        assert instance.snapshot((winner + 1) % count) == {"state": "idle"}
        instance.close()
    finally:
        release.set()
    wait_for(lambda: instance.snapshot(winner), "cancelled")
    assert probes.cpu_check.call_count == 1 and not probes.psu_stress_check.called and not probes.disk_check.called


@pytest.mark.parametrize("status", ["warning", "failed"])
def test_storage_alert_blocks_all_temp_writes(tmp_path, probes, status):
    probes.read_health.return_value["disk"] = report(status)
    instance = jobs.HardwareDiagnostics()
    job = instance.start("test", "disk", "data", tmp_path)
    assert job["steps"] == ["health", "disk"]
    final = wait_for(lambda: instance.snapshot("test"))
    assert [row["status"] for row in final["results"]] == [status, "skipped"]
    probes.read_health.assert_called_once_with()
    probes.disk_check.assert_not_called()
    probes._local_directory.assert_not_called()


def test_low_space_skips_file_creation(app, monkeypatch, probes):
    usage = Mock(return_value=SimpleNamespace(free=100))
    writer = Mock()
    monkeypatch.setattr(diagnostic_probes, "shutil", SimpleNamespace(disk_usage=usage))
    monkeypatch.setattr(diagnostic_probes, "tempfile", SimpleNamespace(TemporaryFile=writer))
    monkeypatch.setattr(jobs, "disk_check", diagnostic_probes.disk_check)
    client = local(app)
    assert client.post(URL, json={"scope": "disk"}).status_code == 200
    rows = wait_for(lambda: client.get(URL).json())["results"]
    assert rows[1]["status"] == "skipped" and "空间" in rows[1]["summary"]
    assert usage.called and not writer.called


def test_network_or_unknown_volume_never_reaches_writer(app, probes):
    probes._local_directory.return_value = False
    client = local(app)
    assert client.post(URL, json={"scope": "disk"}).status_code == 200
    rows = wait_for(lambda: client.get(URL).json())["results"]
    assert rows[1]["status"] == "skipped"
    probes.disk_check.assert_not_called()


def test_probe_error_is_sanitized_and_does_not_end_others(app, probes):
    probes.memory_check.side_effect = OSError("sensitive-local-folder")
    client = local(app)
    assert client.post(URL, json={}).status_code == 200
    saved = wait_for(lambda: client.get(URL).json())
    assert "sensitive-local-folder" not in str(saved)
    assert [row["status"] for row in saved["results"]] == [
        "skipped", "skipped", "skipped", "passed", "passed", "passed", "passed", "passed"
    ]


def test_start_error_sanitized_and_retryable(app, monkeypatch, probes):
    client = local(app)
    with monkeypatch.context() as mp:
        factory = Mock()
        factory.return_value.start.side_effect = RuntimeError("sensitive-worker-name")
        mp.setattr(jobs, "threading", SimpleNamespace(Event=threading.Event, Thread=factory))
        failed = client.post(URL, json={})
        assert failed.status_code == 503 and "sensitive-worker-name" not in failed.text
        assert client.get(URL).json() == {"state": "idle"}
    assert client.post(URL, json={"scope": "cpu"}).status_code == 200
    wait_for(lambda: client.get(URL).json())


def test_unsupported_os_returns_controlled_response(app, probes, monkeypatch):
    monkeypatch.setattr(jobs.platform, "system", lambda: "FreeBSD")
    client = local(app)
    assert client.post(URL, json={}).status_code == 400
    assert client.get(URL).json() == {"state": "idle"}
    assert not any(p.called for p in vars(probes).values())


def test_cancel_during_health_never_begins_disk_write(app, probes):
    client = local(app)
    entered, release = threading.Event(), threading.Event()

    def waiting():
        entered.set()
        release.wait(5)
        return {"disk": report(), "board": report()}

    probes.read_health.side_effect = waiting
    job = client.post(URL, json={"scope": "disk"}).json()
    try:
        assert entered.wait(2)
        assert client.get(URL).json()["current"] == "health"
        assert client.post(f"{URL}/{job['id']}/stop").json()["state"] == "stopping"
    finally:
        release.set()
    wait_for(lambda: client.get(URL).json(), "cancelled")
    probes.read_health.assert_called_once_with()
    probes.disk_check.assert_not_called()


def test_linux_disk_resolves_most_specific_mount_and_escaped_spaces(monkeypatch):
    # Keep this portable, including on Windows, without reading the host mount table.
    monkeypatch.setattr(jobs, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(jobs, "Path", PurePosixPath)
    mounts = (
        "18 1 1:9 / / rw - ext4 /dev/example rw\n"
        "31 18 0:43 / /mnt/work\\040area rw - nfs4 files.local:/ rw\n"
        "32 18 0:44 / /mnt/work\\040area/data rw - xfs /dev/data rw\n"
        "33 18 0:45 / /tmp rw - tmpfs tmpfs rw\n"
    )
    monkeypatch.setattr(jobs, "open", lambda *a, **kw: io.StringIO(mounts), raising=False)
    directory = Mock()
    directory.is_absolute.return_value = True
    for path, allowed in (("/home/test", True), ("/mnt/work area/public", False),
                          ("/mnt/work area/data/a", True), ("/tmp/private", False)):
        directory.resolve.return_value = PurePosixPath(path)
        assert jobs._local_directory(directory) is allowed
    directory.resolve.side_effect = FileNotFoundError()
    assert not jobs._local_directory(directory)


def test_windows_drive_type_checked_before_and_after_resolution(monkeypatch):
    import ctypes

    types = {"C:\\": 3, "F:\\": 2, "Z:\\": 4, "R:\\": 6}
    drive_type = Mock(side_effect=lambda anchor: types.get(anchor, 0))
    monkeypatch.setattr(jobs, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=SimpleNamespace(GetDriveTypeW=drive_type)), raising=False)
    directory = Mock()
    directory.is_absolute.return_value = True
    for anchor, target, allowed in (("C:\\", "C:\\", True), ("F:\\", "F:\\", True),
                                    ("Z:\\", "Z:\\", False), ("R:\\", "R:\\", False),
                                    ("C:\\", "Z:\\", False), ("C:\\", r"\\host\share", False)):
        directory.anchor = anchor
        directory.resolve.return_value.anchor = target
        assert jobs._local_directory(directory) is allowed


def test_shutdown_prevents_late_writes(tmp_path, probes):
    instance = jobs.HardwareDiagnostics()
    instance.close()
    with pytest.raises(RuntimeError):
        instance.start("local", "disk", "data", tmp_path)
    probes.disk_check.assert_not_called()


def test_anonymous_session_cannot_start_or_read(app, probes):
    app.state.owner_channel.store.update({"cosmic_account": {"logged_in": True}})
    assert_denied(local(app), 401, "example-job")
    probes.cpu_check.assert_not_called()


def _test_board(monkeypatch, count=2):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cards = [dict(index=i, name="Tesla V100", gpu_uuid=f"GPU-12345678-1234-1234-1234-{i:012d}",
                  vram_total_mib=16384, compute_available=True) for i in range(count)]
    monkeypatch.setattr(api, "get_hardware_snapshot", lambda **kw: {"gpus": cards})
    return cards


@pytest.mark.parametrize("scope", ["gpu_burn", "dcgm"])
def test_optional_gpu_uses_confirmed_uuid_and_shared_queue(app, probes, monkeypatch, scope):
    from cosmicvllm import gpu_checks
    client = local(app)
    cards = _test_board(monkeypatch)
    call = Mock(return_value=report("skipped"))
    monkeypatch.setattr(gpu_checks, "run_check", call)
    endpoint = URL + "/gpu"
    body = dict(scope=scope, gpu_uuid=cards[1]["gpu_uuid"], confirmation="run-single-gpu-load")
    # A standard self-test must never launch a GPU tool.
    assert client.post(URL, json={}).status_code == 200
    wait_for(lambda: client.get(URL).json())
    call.assert_not_called()
    for invalid in (dict(scope=scope), {**body, "gpu_uuid": "0"}, {**body, "confirmation": False},
                    {**body, "command": "unexpected"}, {**body, "scope": "all"}):
        assert client.post(endpoint, json=invalid).status_code == 422
    assert client.post(URL, json={"scope": scope}).status_code == 422
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert client.post(endpoint, json=body).status_code == 409
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    call.assert_not_called()
    assert client.post(endpoint, json=body).status_code == 200
    job = wait_for(lambda: client.get(URL).json())
    assert job["gpu_index"] == 1 and job["results"][0]["status"] == "skipped"
    assert job["steps"] == [scope] and call.call_count == 1
    assert call.call_args.args[0] == scope and call.call_args.args[3] == cards[1]["gpu_uuid"]


def test_gpu_short_test_stops_and_prevents_overlap(app, monkeypatch):
    from cosmicvllm import gpu_checks
    pending = threading.Event()

    def run(key, cancel, root, uuid):
        pending.set()
        assert cancel.wait(4)
        return report("cancelled")

    monkeypatch.setattr(gpu_checks, "run_check", run)
    client = local(app)
    card = _test_board(monkeypatch)[0]
    body = dict(scope="gpu_burn", gpu_uuid=card["gpu_uuid"], confirmation="run-single-gpu-load")
    response = client.post(URL + "/gpu", json=body)
    assert response.status_code == 200
    assert pending.wait(2)
    assert client.post(URL + "/gpu", json=body).status_code == 409
    assert client.post(URL, json={}).status_code == 409
    assert client.post(URL + "/" + response.json()["id"] + "/stop").status_code == 200
    assert wait_for(lambda: client.get(URL).json(), "cancelled")["results"] == []
