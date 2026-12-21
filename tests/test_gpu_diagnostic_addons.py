"""No system packages, network, authorization dialogs, drivers or GPU work."""
import os
import json
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from cosmicvllm import gpu_diagnostic_addons as diag, plugins
from cosmicvllm.config import CosmicConfig


@pytest.fixture
def linux(monkeypatch, tmp_path):
    monkeypatch.setattr(diag, "_CHECKS", {})
    monkeypatch.setattr(diag.platform, "system", lambda: "Linux")
    monkeypatch.setattr(diag.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(diag.platform, "libc_ver", lambda: ("glibc", "2.35"))
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for name in ("getuid", "geteuid"):
        monkeypatch.setattr(diag.os, name, lambda: 1000, raising=False)
    monkeypatch.setattr(diag, "_which", lambda cmd: cmd != "dcgmi")
    monkeypatch.setattr(diag, "_can_sudo_nopasswd", lambda: False)
    monkeypatch.setattr(diag, "_has_polkit_agent", lambda: True)
    monkeypatch.setattr(plugins, "_can_sudo_nopasswd", lambda: False)
    monkeypatch.setattr(diag, "_toolkit", lambda cuda, legacy: "/usr/local/cuda-12.8")
    monkeypatch.setattr(plugins, "default_runtimes_dir", lambda: tmp_path)
    monkeypatch.setattr(plugins, "get_tailscale_status", lambda cfg: {})
    monkeypatch.setattr(plugins, "detect_cuda_environment", lambda **kwargs: {})
    monkeypatch.setattr(plugins, "_detect_todesk", lambda edition: {"installed": False, "note": ""})
    monkeypatch.setattr(plugins, "get_doctor_report", lambda *args, **kw: {})
    monkeypatch.setattr(plugins, "probe_cosmic_hyper_status", lambda *args, **kw: {})
    monkeypatch.setattr(plugins, "has_multi_turboquant", lambda path: False)
    monkeypatch.setattr(CosmicConfig, "resolved_binaries", lambda self: {})
    monkeypatch.setattr(plugins, "ADDON_TASKS", plugins.AddonTaskManager())
    monkeypatch.setattr(plugins.threading, "Thread", lambda target, **kw: mock.Mock(start=target))
    gpu = dict(name="Tesla V100-SXM2-32GB", index=0, gpu_uuid="GPU-V100", device_hex="1DB5",
               compute_available=True, volta_revive_supported=True)
    hw = dict(gpus=[gpu], bare_gpus=[gpu], gpu_inventory_complete=True, driver_version="580.196.07",
              nvidia_kernel_flavor="proprietary", has_volta_gpu=True, cuda_version="13.0", volta_driver_ok=True)
    monkeypatch.setattr(plugins, "get_hardware_snapshot", lambda force: hw)
    return CosmicConfig(), hw


def test_volta_driver_cuda_13_uses_cuda_12_tools(linux):
    cfg, hw = linux
    rows = {a["id"]: a for a in plugins.get_addons(cfg, hw, "linux")}
    for key in diag.NAMES:
        assert rows[key]["can_install"] and rows[key]["plan_id"]
        assert "_variant" not in rows[key] and not rows[key]["required"]
    assert "V100" in rows["gpu_unlock"]["summary"] and not rows["gpu_unlock"]["can_install"]
    assert "CUDA 12" in rows["dcgm"]["summary"] and "SM 7.0" in rows["gpu_burn"]["summary"]
    assert rows["volta_revive"]["can_install"]
    assert rows["dcgm"]["plan_id"] != rows["gpu_burn"]["plan_id"]


def test_consumer_13_level_one(linux):
    cfg, hw = linux
    hw.update(has_volta_gpu=False, nvidia_kernel_flavor="open")
    hw["gpus"][0].update(name="NVIDIA GeForce RTX 5080", device_hex="2C02", volta_revive_supported=False)
    rows = {a["id"]: a for a in plugins.get_addons(cfg, hw, "linux")}
    assert "CUDA 13" in rows["dcgm"]["summary"] and "一级" in rows["dcgm"]["summary"]
    assert "50 系列" in rows["gpu_unlock"]["summary"]


@pytest.mark.parametrize("issue", ["no_driver", "partial", "toolkit", "apt", "display", "root", "arch", "occupied"])
def test_explains_unavailable(linux, issue, monkeypatch, tmp_path):
    _, hw = linux
    if issue == "partial":
        hw["gpu_inventory_complete"] = False
    if issue == "toolkit":
        monkeypatch.setattr(diag, "_toolkit", lambda *args: "")
    if issue == "apt":
        monkeypatch.setattr(diag, "_which", lambda cmd: cmd in {"make", "g++"})
    if issue == "display":
        monkeypatch.delenv("DISPLAY")
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        # Without DISPLAY or sudo, APT authorization is unavailable.
        monkeypatch.setattr(diag, "_which", lambda cmd: cmd not in {"dcgmi", "sudo"})
    if issue == "root":
        monkeypatch.setattr(os, "geteuid", lambda: 0)
    if issue == "arch":
        monkeypatch.setattr(diag.platform, "machine", lambda: "arm64")
    if issue == "occupied":
        (tmp_path / "gpu-burn").mkdir()
    rows = diag.catalog(hw, {}, tmp_path, ready=issue != "no_driver", assigned=hw["gpus"])
    blocked = {"toolkit": set(), "occupied": {"gpu_burn"}, "apt": {"dcgm"}, "display": {"dcgm"}}
    if issue == "toolkit":
        assert rows[0]["requires_sudo"] and "安装依赖" in rows[0]["action_label"]
        assert "12.8" in rows[0]["summary"] and "apt-get update" in rows[0]["setup_hint"]
    assert {a["id"] for a in rows if not a["can_install"]} == blocked.get(issue, set(diag.NAMES))
    for a in rows:
        assert a["summary"] and bool(a["plan_id"]) == a["can_install"]


@pytest.mark.parametrize("edition", ["windows", "macos"])
def test_linux_diagnostics_not_installed_from_other_editions(linux, edition):
    cfg, hw = linux
    assert not set(diag.NAMES).intersection(a["id"] for a in plugins.get_addons(cfg, hw, edition))
    for key in diag.NAMES:
        assert not plugins.install_addon(key, cfg, edition, driver_plan="x")["ok"]


@pytest.mark.parametrize("key", ["dcgm", "gpu_burn"])
@pytest.mark.parametrize("case", ["ok", "duplicate", "stale", "remote", "bad_password", "missing", "changed", "failure"])
def test_installation_requires_matching_local_plan(linux, monkeypatch, key, case):
    cfg, hw = linux
    item = next(a for a in plugins.get_addons(cfg, hw, "linux") if a["id"] == key)
    plan = {"missing": "", "stale": "old"}.get(case, item["plan_id"])
    invoked = []

    def run(variant, recheck, progress, **kw):
        invoked.append(variant)
        progress(42, "检查环境")
        if case == "duplicate":
            assert not plugins.install_addon(key, cfg, "linux", driver_plan=plan)["ok"]
        if case == "changed":
            hw["gpus"][0]["gpu_uuid"] = "replaced"
        if case == "failure":
            raise OSError("raw_private_path")
        recheck()
        if key == "dcgm":
            monkeypatch.setattr(diag, "_installed_dcgm", lambda major: True)
        else:
            monkeypatch.setattr(diag, "verified_burn_dir", lambda root: root)

    check = mock.Mock()
    monkeypatch.setattr(diag, "check_available", check)
    monkeypatch.setattr(diag, "install_burn", lambda root, *args, **kw: run(*args, **kw))
    monkeypatch.setattr(diag, "install_dcgm", run)
    monkeypatch.setattr(plugins, "_verify_sudo_password", lambda pwd: pwd == "good-pass")
    result = plugins.install_addon(key, cfg, "linux", driver_plan=plan, is_remote=case == "remote",
                                   sudo_password="wrong" if case == "bad_password" else "")
    if case in {"remote", "missing"} or (case == "bad_password" and item["requires_sudo"]):
        assert not result["ok"] and not invoked and not plugins.ADDON_TASKS.list_recent()
        if case == "bad_password":
            assert result.get("needs_sudo_password") is True
        return
    task = plugins.ADDON_TASKS.get(result["task"]["id"])
    assert task["status"] == ("completed" if case in {"ok", "duplicate", "bad_password"} else "failed")
    assert bool(invoked) == (case != "stale")
    assert "raw_private_path" not in str(task)
    if task["status"] == "completed":
        assert task["progress"] == 100 and "未启动测试" in task["message"]
        check.assert_called_once()
    else:
        check.assert_not_called()
    assert not plugins._GPU_DIAG_LOCK.locked()


@pytest.mark.parametrize("edition,engine,ready", [
    ("macos", "cosmic_mlx", True), ("macos", "llamacpp", False),
    ("windows", "freetoken", True), ("linux", "strata", True),
    ("linux", "llamacpp", False), ("windows", "kt", False), ("linux", "cosmic_mlx", False),
])
def test_default_component_uses_dedicated_runtime(linux, monkeypatch, edition, engine, ready):
    cfg, _ = linux
    monkeypatch.setattr(CosmicConfig, "resolved_binaries", lambda self: {engine: "/example"})
    monkeypatch.setattr(plugins, "dedicated_ready", lambda path: path == "/example")
    payload = plugins.get_all_plugins(cfg, {}, edition)
    assert [p["id"] for p in payload["pending_required_items"]] == ([] if ready else ["cosmic_turbo"])


@pytest.mark.parametrize("key", ["todesk", "todesk_addon", "companion"])
def test_linux_todesk_routes_to_official_page(linux, key):
    cfg, _ = linux
    with mock.patch.object(plugins, "_run_privileged_stream") as run, mock.patch.object(plugins.ADDON_TASKS, "create") as create:
        result = (plugins.install_companion_tool("todesk", cfg, "linux") if key == "companion"
                  else plugins.install_addon(key, cfg, "linux"))
        assert result["ok"] and result["open_url"] == "https://www.todesk.com/linux.html?product=remote&type=individual"
        create.assert_not_called()
        run.assert_not_called()


@pytest.mark.parametrize("source", ["packaged", "development", "modified", "absent"])
def test_offline_gpu_burn_accepts_only_verified_sources(tmp_path, source, monkeypatch):
    inputs = diag._source_dir()
    dest = tmp_path / "staging"
    dest.mkdir()
    if source == "packaged":
        import shutil
        package = tmp_path / "resources"
        shutil.copytree(inputs, package / "scripts" / "gpu-burn")
        monkeypatch.setattr(diag, "__file__", str(package / "backend" / "cosmicvllm" / "gpu_diagnostic_addons.py"))
        inputs = package / "scripts" / "gpu-burn"
    if source in ("packaged", "development"):
        diag._stage_sources(dest, mock.Mock())
        assert "BSD 2-Clause" in (dest / "LICENSE").read_text()
        for name in diag.BURN_HASHES:
            assert (dest / name).read_bytes() == (inputs / name).read_bytes()
    else:
        monkeypatch.setattr(diag, "_source_dir", lambda: tmp_path)
        if source == "modified":
            (tmp_path / "Makefile").write_bytes(b"changed")
        with pytest.raises(diag.InstallError):
            diag._stage_sources(dest, mock.Mock())
        assert not any(dest.iterdir())


def test_gpu_burn_checks_help_without_running_load(tmp_path):
    (tmp_path / "compare.fatbin").write_bytes(b"fatbin")
    with mock.patch.object(subprocess, "Popen") as popen, mock.patch.object(subprocess, "run") as run:
        popen.return_value.wait.return_value = 0
        run.return_value = subprocess.CompletedProcess([], 0, b"GPU Burn\n")
        diag._build(tmp_path, "/usr/local/cuda-12.8", 70, mock.Mock())
        assert "COMPUTE=70" in popen.call_args.args[0]
        assert run.call_args.args[0] == [str(tmp_path / "gpu_burn"), "-h"]


@pytest.mark.parametrize("case", ["official", "cn", "unknown", "removed", "foreign", "upgrading", "empty"])
def test_dcgm_preview_only(case, monkeypatch):
    package = "datacenter-gpu-manager-4-cuda12"
    server = {"cn": "nvidia.cn", "unknown": "example.org"}.get(case, "nvidia.com")
    policy = f"{package} | 1:4.8.0-2 | https://developer.download.{server}/compute/cuda/repos/ubuntu2204/x86_64  Packages"
    diagnostic = "datacenter-gpu-manager-4-proprietary-cuda12"
    policy += "\n" + policy.replace(package, diagnostic)
    preview = f"Inst {package} (1:4.8.0-2 CUDA [amd64])\nInst libopenmpi3 (4.1.2 Ubuntu [amd64])\n"
    preview += f"Inst {diagnostic} (1:4.8.0-2 CUDA [amd64])\n"
    preview += {"removed": "Remv other", "foreign": "Inst unrelated (1.0)", "upgrading": "Inst dcgmi [1:4.0] (1:4.8.0)"}.get(case, "")
    calls = mock.Mock(side_effect=[policy, "" if case == "empty" else preview, policy])
    monkeypatch.setattr(diag, "_apt_output", calls)
    if case in {"official", "cn"}:
        cmd = diag._apt_plan(12)
        assert "--no-remove" in cmd and "--no-upgrade" in cmd
        assert package + "=1:4.8.0-2" in cmd and "datacenter-gpu-manager-4-proprietary-cuda12=1:4.8.0-2" in cmd
        assert "--simulate" in calls.call_args_list[1].args[0]
    else:
        with pytest.raises(diag.InstallError):
            diag._apt_plan(12)


@pytest.mark.parametrize("rc,verified", [(0, True), (0, False), (126, False), (100, False)])
def test_dcgm_authorization_and_postcheck(rc, verified, monkeypatch):
    monkeypatch.setattr(diag, "_apt_plan", lambda major: ["/usr/bin/apt-get"])
    monkeypatch.setattr(diag, "_installed_dcgm", lambda major: verified)
    monkeypatch.setattr(diag, "_can_sudo_nopasswd", lambda: False)
    monkeypatch.setattr(diag.shutil, "which", lambda cmd, path=None: None)
    recheck = mock.Mock()
    with mock.patch.object(subprocess, "Popen") as popen:
        popen.return_value.wait.side_effect = [subprocess.TimeoutExpired("test", 10), rc]
        if verified:
            diag.install_dcgm(12, recheck, mock.Mock())
        else:
            with pytest.raises(diag.InstallError):
                diag.install_dcgm(12, recheck, mock.Mock())
        assert popen.call_args.args[0] == ["/usr/bin/pkexec", "--disable-internal-agent", "/usr/bin/apt-get"]
        recheck.assert_called_once()


def test_dcgm_requires_diagnostics_package(monkeypatch):
    monkeypatch.setattr(diag, "_which", lambda cmd: True)
    with mock.patch.object(subprocess, "run") as run:
        run.return_value = subprocess.CompletedProcess([], 0, "install ok installed\n")
        assert not diag._installed_dcgm(12)
        run.return_value = subprocess.CompletedProcess([], 0, "install ok installed\n" * 2)
        assert diag._installed_dcgm(12)
        assert "datacenter-gpu-manager-4-proprietary-cuda12" in run.call_args.args[0]


@pytest.mark.parametrize("driver,expected", [("12.2", "12.2"), ("12.7", "12.6"), ("13.1", "12.8"), ("unknown", "")])
def test_gpu_burn_compiler_compatible_with_ptx(driver, expected):
    assert diag._build_version({"cuda_version": driver}) == expected


@pytest.mark.parametrize("problem", ["missing", "thirdparty", "wrongversion", "normal", "driver", "upgrade", "remove"])
def test_compiler_plan_only_signed_index_packages(monkeypatch, problem):
    packages = ["cuda-nvcc-12-8", "cuda-cudart-dev-12-8", "libcublas-dev-12-8", "cuda-driver-dev-12-8"]
    base = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64"
    policy = "\n".join(f"{pkg} | 12.8.1-1 | {base} Packages" for pkg in packages)
    preview = "".join(f"Inst {pkg} (12.8.1-1 CUDA [amd64])\n" for pkg in packages + ["g++", "make", "build-essential"])
    override = {
        "driver": "Inst nvidia-driver-580 (580.1 Ubuntu [amd64])",
        "upgrade": "Inst make [1] (2 Ubuntu [amd64])",
        "remove": "Remv libcuda1",
    }
    changes = policy
    if problem == "thirdparty":
        changes += "\n" + policy.replace(base, "https://example.org")
    if problem == "wrongversion":
        changes = changes.replace("12.8.1-1", "12.8.1-2")
    monkeypatch.setattr(diag, "_apt_output", mock.Mock(side_effect=[
        "" if problem == "missing" else policy, preview + override.get(problem, ""), changes,
    ]))
    if problem == "normal":
        cmd = diag._compiler_plan("12.8")
        assert "cuda-nvcc-12-8=12.8.1-1" in cmd and "libcublas-dev-12-8=12.8.1-1" in cmd
        assert "--no-remove" in cmd and "--no-upgrade" in cmd and "--no-install-recommends" in cmd
        assert "APT::Get::AllowUnauthenticated=false" in cmd
    else:
        with pytest.raises(diag.InstallError) as error:
            diag._compiler_plan("12.8")
        if problem == "missing":
            assert "cuda-keyring" in str(error.value) and "apt-get update" in str(error.value)


def test_missing_compiler_without_authorization(linux, monkeypatch, tmp_path):
    _, hw = linux
    monkeypatch.setattr(diag, "_toolkit", lambda *args: "")
    monkeypatch.setattr(diag, "_which", lambda tool: tool not in {"pkexec", "sudo", "dcgmi"})
    rows = diag.catalog(hw, {}, tmp_path, ready=True, assigned=hw["gpus"])
    for row in rows:
        assert not row["plan_id"] and ("pkexec" in row["summary"] or "sudo" in row["summary"])


def test_dcgm_prompts_sudo_when_no_polkit_agent_and_auto_installs_cuda_keyring(linux, monkeypatch, tmp_path):
    cfg, hw = linux
    monkeypatch.setattr(diag, "_has_polkit_agent", lambda: False)
    item = next(a for a in plugins.get_addons(cfg, hw, "linux") if a["id"] == "dcgm")
    assert item["can_install"] and item["requires_sudo"]

    # 1. Without polkit agent or password, returns needs_sudo_password so UI opens sudo modal cleanly
    res = plugins.install_addon("dcgm", cfg, "linux", driver_plan=item["plan_id"])
    assert not res["ok"] and res.get("needs_sudo_password") is True

    # 2. With valid sudo password, auto-installs missing NVIDIA repo + DCGM + enables nvidia-dcgm service
    monkeypatch.setattr(plugins, "_verify_sudo_password", lambda pwd: pwd == "secret123")
    plan_calls = {"n": 0}
    def fake_plan(major):
        plan_calls["n"] += 1
        if plan_calls["n"] == 1:
            raise diag.InstallError("NVIDIA 官方索引中缺少 datacenter-gpu-manager-4-cuda12。")
        return ["/usr/bin/apt-get", "install", "datacenter-gpu-manager-4-cuda12=1:4.8.0-2"]

    repo_setup = mock.Mock()
    auth_cmds = []
    def fake_auth(cmd, progress, *, sudo_password=""):
        auth_cmds.append((cmd, sudo_password))
        if "install" in cmd:
            monkeypatch.setattr(diag, "_installed_dcgm", lambda major: True)

    monkeypatch.setattr(diag, "_apt_plan", fake_plan)
    monkeypatch.setattr(diag, "_ensure_nvidia_apt_repo", repo_setup)
    monkeypatch.setattr(diag, "_authorize_apt", fake_auth)
    monkeypatch.setattr(diag.shutil, "which", lambda cmd, path=None: "/usr/bin/systemctl" if cmd == "systemctl" else None)
    monkeypatch.setattr(diag, "dcgm_gpu_ids", lambda: {"GPU-V100": 0})
    monkeypatch.setattr(diag, "check_available", mock.Mock())

    res2 = plugins.install_addon("dcgm", cfg, "linux", driver_plan=item["plan_id"], sudo_password="secret123")
    assert res2["ok"] is True
    task = plugins.ADDON_TASKS.get(res2["task"]["id"])
    assert task["status"] == "completed"
    repo_setup.assert_called_once()
    assert any("apt-get" in c[0][0] and c[1] == "secret123" for c in auth_cmds)
    assert any(c[0] == ["/usr/bin/systemctl", "enable", "--now", "nvidia-dcgm"] for c in auth_cmds)
    assert "secret123" not in str(task)


def _make_artifacts(folder):
    exe = folder / "gpu_burn"
    exe.write_bytes(b"\x7fELF-test")
    exe.chmod(0o700)
    (folder / "compare.fatbin").write_bytes(b"fatbin")


@pytest.mark.parametrize("change", ["elf", "compare", "symlink", "permissions", "unknown", "none"])
def test_gpu_burn_checks_intact_local_build(tmp_path, change):
    if os.name != "posix":
        pytest.skip("Linux-only artifacts")
    folder = tmp_path / "gpu-burn"
    folder.mkdir(mode=0o700)
    _make_artifacts(folder)
    stamp = folder / "factory-build.json"
    stamp.write_text(json.dumps(diag._build_manifest(folder)))
    assert diag.verified_burn_dir(tmp_path) == folder
    if change == "elf":
        (folder / "gpu_burn").write_bytes(b"\x7fELFreplaced")
    elif change == "compare":
        (folder / "compare.fatbin").write_bytes(b"")
    elif change == "symlink":
        dest = (folder / "gpu_burn").rename(folder / "other")
        (folder / "gpu_burn").symlink_to(dest)
    elif change == "permissions":
        folder.chmod(0o777)
    elif change == "unknown":
        stamp.unlink()
    assert bool(diag.verified_burn_dir(tmp_path)) == (change == "none")


@pytest.mark.parametrize("change", [False, True])
def test_gpu_burn_compiler_install_rechecks_hardware(linux, monkeypatch, tmp_path, change):
    cfg, hw = linux
    monkeypatch.setattr(os, "geteuid", lambda: tmp_path.stat().st_uid)
    if not os.geteuid():
        pytest.skip("Desktop user required")
    monkeypatch.setattr(diag, "_toolkit", lambda *args: "")
    monkeypatch.setattr(diag, "_compiler_plan", lambda version: ["apt-test", version])
    monkeypatch.setattr(diag, "_has_development_files", lambda folder: True)
    monkeypatch.setattr(diag.shutil, "disk_usage", lambda root: mock.Mock(free=500 * 1024**2))
    monkeypatch.setattr(diag, "_publish", lambda folder, dest: folder.rename(dest))
    monkeypatch.setattr(diag, "_build", lambda package, *args: _make_artifacts(package))
    calls = []

    def authorize(cmd, progress, *, sudo_password=""):
        calls.append(cmd)
        monkeypatch.setattr(diag, "_toolkit", lambda *args: "/usr/local/cuda-12.8")
        if change:
            hw["gpus"][0]["gpu_uuid"] = "GPU-changed"

    monkeypatch.setattr(diag, "_authorize_apt", authorize)
    monkeypatch.setattr(diag, "_probe", mock.Mock(return_value="ID 0: Tesla V100, 32000MB"))
    item = next(a for a in plugins.get_addons(cfg, hw, "linux") if a["id"] == "gpu_burn")
    result = plugins.install_addon("gpu_burn", cfg, "linux", driver_plan=item["plan_id"])
    task = plugins.ADDON_TASKS.get(result["task"]["id"])
    assert calls == [["apt-test", "12.8"]]
    assert bool(diag.verified_burn_dir(tmp_path)) == (not change)
    if change:
        assert task["status"] == "failed" and "变化" in task["message"]
        diag._probe.assert_not_called()
    else:
        assert task["status"] == "completed"
        assert diag._probe.call_args.args[0] == [str(tmp_path / "gpu-burn/gpu_burn"), "-l"]
        assert diag._probe.call_args.args[1] == tmp_path / "gpu-burn"


@pytest.mark.parametrize("case", ["ready", "other", "offline", "missing", "remote", "stale", "duplicate"])
def test_dcgm_readiness_checks_only_discovery_and_help(linux, monkeypatch, case):
    cfg, hw = linux
    uuid = "GPU-1d82f4df-3cf9-150d-088b-52f18f8654e1"
    hw["gpus"][0]["gpu_uuid"] = uuid if case != "other" else "GPU-other"
    monkeypatch.setattr(diag, "_installed_dcgm", lambda major: True)
    monkeypatch.setattr(diag, "install_dcgm", mock.Mock())
    output = f"| 3    | Name: Tesla V100 |\n|  | Device UUID: {uuid} |\n"
    if case == "duplicate":
        output *= 2
    if case == "offline":
        output = ""
    discovery = subprocess.CompletedProcess([], int(case == "offline"), output, "")
    help_result = subprocess.CompletedProcess([], 0, "Usage: dcgmi diag" + (" --run" if case != "missing" else ""), "")
    run = mock.Mock(side_effect=[help_result, discovery])
    monkeypatch.setattr(subprocess, "run", run)

    def row():
        return next(a for a in plugins._gpu_tools(hw, {}) if a["id"] == "dcgm")

    item = row()
    assert item["installed"] and not item["diagnostic_ready"] and item["check_plan_id"] and not item["plan_id"]
    run.assert_not_called()
    result = plugins.install_addon("dcgm", cfg, "linux", is_remote=case == "remote",
                                   driver_plan="old" if case == "stale" else item["check_plan_id"])
    diag.install_dcgm.assert_not_called()
    if case == "remote":
        assert not result["ok"]
        run.assert_not_called()
        return
    task = plugins.ADDON_TASKS.get(result["task"]["id"])
    assert (task["status"] == "completed") == (case == "ready")
    assert row()["diagnostic_ready"] == (case == "ready")
    if case == "offline":
        assert "systemctl start nvidia-dcgm" in task["message"]
    if case == "stale":
        run.assert_not_called()
    else:
        commands = [c.args[0] for c in run.call_args_list]
        assert commands[0] == ["/usr/bin/dcgmi", "diag", "--help"]
        if case != "missing":
            assert commands[1:] == [["/usr/bin/dcgmi", "discovery", "-l"]]
    if case == "ready":
        hw["driver_version"] = "580.196.08"
        assert not row()["diagnostic_ready"]
