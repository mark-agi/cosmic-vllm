"""Public Linux bundle. No privileged operations or network access in these tests."""
import os
from pathlib import Path
import subprocess
from unittest import mock

import pytest

from cosmicvllm import plugins
from cosmicvllm.hardware import GPU_UNLOCK_SUPPORTED_IDS
from cosmicvllm.config import CosmicConfig


@pytest.mark.parametrize("addon", ["volta_revive", "gpu_unlock"])
@pytest.mark.parametrize("remote", [True, False])
def test_privilege_is_not_a_local_install_plan(addon, remote):
    with mock.patch.object(plugins.platform, "system", return_value="Linux"), \
         mock.patch.object(plugins.ADDON_TASKS, "create") as create, \
         mock.patch.object(plugins, "_run_privileged_stream") as privileged, \
         mock.patch.object(plugins.subprocess, "run") as run:
        r = plugins.install_addon(addon, CosmicConfig(), "linux", sudo_password="unused", is_remote=remote)
        assert not r["ok"] and not r["can_install"] and not r.get("needs_sudo_password")
        create.assert_not_called()
        privileged.assert_not_called()
        run.assert_not_called()


def test_no_installation_for_foreign_host_and_incomplete_inventory():
    gpu = dict(name="RTX 4070", device_hex="2786", gpu_unlock_supported=True)
    hw = dict(gpus=[gpu], nvidia_kernel_flavor="open", driver_version="580.196.07")
    with mock.patch.object(plugins.platform, "system", return_value="Darwin"):
        addons = plugins.get_addons(CosmicConfig(), hw, edition="linux")
        statuses = [plugins.get_gpu_unlock_status(hw, "linux"),
                    plugins.get_volta_revive_status(hw, edition="linux")]
    assert statuses[0]["hardware_supported"] and not statuses[0]["linux_install_commands"]
    for item in statuses:
        addon = next(a for a in addons if a["id"] == item["id"])
        assert not addon["command"] and not addon["download_url"]
        for entry in (item, addon):
            assert not entry["can_install"] and not entry["required"] and not entry["can_rollback"]
            assert "必装" not in entry["name"] and "安装" != entry["action_label"]


def test_installed_module_stays_visible_when_hardware_changes():
    with mock.patch.object(plugins.platform, "system", return_value="Linux"), \
         mock.patch.object(plugins.os.path, "exists", return_value=True), \
         mock.patch.object(Path, "read_text", return_value="gpu_unlock.targets=all"), \
         mock.patch.object(plugins, "_rollback_configured", return_value=True):
        status = plugins.get_gpu_unlock_status({}, "linux")
        assert status["active"] and status["installed"] and status["can_rollback"]
        assert not status["can_install"] and not status["hardware_supported"]


@pytest.mark.parametrize("scenario", ["remote", "absent", "modified", "local", "failure"])
def test_rollback_requires_explicit_local_action_and_verified_script(scenario):
    cfg = CosmicConfig()
    source = plugins._rollback_source()
    assert source
    with mock.patch.object(plugins.platform, "system", return_value="Linux"), \
         mock.patch.object(plugins, "_can_sudo_nopasswd", return_value=True), \
         mock.patch.object(plugins, "get_gpu_unlock_status", return_value={"can_rollback": scenario!="absent"}), \
         mock.patch.object(plugins, "_run_privileged_stream", return_value=int(scenario=="failure")) as run, \
         mock.patch.object(plugins.threading, "Thread") as thread, \
         mock.patch.object(Path, "read_bytes", return_value=b"changed" if scenario=="modified" else source.encode()):
        thread.side_effect = lambda target, **kw: mock.Mock(start=target)
        result = plugins.install_addon("gpu_unlock_rollback", cfg, "linux", is_remote=scenario=="remote")
        if scenario in ("local", "failure"):
            assert result["ok"]
            run.assert_called_once()
            assert run.call_args.args[0] == ["/bin/bash", "-p", "-c", source, "gpu-unlock", "rollback"]
            task = plugins.ADDON_TASKS.get(result["task"]["id"])
            assert task["status"] == ("completed" if scenario=="local" else "failed")
            assert task["reboot_required"] == (scenario=="local")
        else:
            assert not result["ok"]
            run.assert_not_called()


@pytest.mark.skipif(os.name == "nt", reason="Linux shell helper")
def test_sh_rejects_install_without_fetch_or_privilege():
    script = plugins._rollback_source()
    for forbidden in ["curl ", "wget ", "https://", "apt-get ", "dkms remove", "rm -rf", "modprobe "]:
        assert forbidden not in script
    subprocess.run(["/bin/bash", "-n", "-c", script], check=True)
    proc = subprocess.run(["/bin/bash", "-p", "-c", script, "gpu-unlock", "install"], capture_output=True)
    assert proc.returncode == 2


@pytest.mark.skipif(os.name == "nt", reason="Linux shell helper")
@pytest.mark.parametrize("scenario", ["success", "unsupported", "duplicate", "update_failed", "no_effect"])
def test_offline_rollback_preserves_settings_and_restores_on_failure(tmp_path, scenario):
    # Import the embedded functions without invoking the production entry point.
    helper = plugins._rollback_source().split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    ns = {"__name__": "test"}
    exec(compile(helper, "<rollback>", "exec"), ns)
    grub = tmp_path / "grub"
    generated = tmp_path / "grub.cfg"
    original = 'GRUB_TIMEOUT=5\nGRUB_CMDLINE_LINUX_DEFAULT="quiet  gpu_unlock.targets=all splash"\n'
    if scenario == "unsupported":
        original = original.replace("=all", "=custom")
    if scenario == "duplicate":
        original += original
    grub.write_text(original)
    grub.chmod(0o644)
    generated.write_text("linux /vmlinuz quiet module_blacklist=gpu_unlock splash\n" if scenario!="no_effect" else "")
    real_stat = Path.stat

    def test_stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        if path == grub:
            return os.stat_result(st[:4]+(0,)+st[5:])
        return st

    with mock.patch.object(Path, "stat", test_stat), mock.patch.object(subprocess, "run") as update:
        if scenario == "update_failed":
            update.side_effect = [subprocess.CalledProcessError(1, "test"), None]
        if scenario == "success":
            ns["rollback"](grub, generated)
            assert grub.read_text() == original.replace("gpu_unlock.targets=all", "module_blacklist=gpu_unlock")
            update.assert_called_once_with(["/usr/sbin/update-grub"], check=True)
        else:
            with pytest.raises((ValueError, subprocess.CalledProcessError)):
                ns["rollback"](grub, generated)
            assert grub.read_text() == original
            assert update.call_count == (2 if scenario in ("update_failed", "no_effect") else 0)
        if update.called:
            assert next(tmp_path.glob("cosmic-grub-*/original")).read_text() == original



def fixture_hw(*ids, flavor="proprietary"):
    cards = []
    for i, device in enumerate(ids):
        info = GPU_UNLOCK_SUPPORTED_IDS.get(device)
        name = info[1] if info else {"1DB5": "Tesla V100-SXM2-32GB", "1DBA": "Quadro GV100", "2C02": "RTX 5080"}[device]
        cards.append(dict(index=i, device_hex=device, name=name, gpu_uuid=f"GPU-{device}-{i}",
                          compute_available=True, gpu_unlock_supported=bool(info),
                          gpu_unlock_status=info[2] if info else "Unsupported",
                          volta_revive_supported=device in ("1DB5", "1DBA")))
    return dict(gpus=cards, bare_gpus=cards, gpu_inventory_complete=True, driver_version="580.196.07",
                nvidia_kernel_flavor=flavor, has_volta_gpu=any(c["volta_revive_supported"] for c in cards),
                volta_driver_ok=True)


@pytest.fixture
def linux_host(monkeypatch, tmp_path):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(plugins.platform, "system", lambda: "Linux")
    monkeypatch.setattr(plugins.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(plugins.platform, "libc_ver", lambda: ("glibc","2.35"))
    for fn in ("getuid", "geteuid"):
        monkeypatch.setattr(plugins.os, fn, lambda: 1000, raising=False)
    monkeypatch.setattr(plugins, "default_runtimes_dir", lambda: tmp_path)
    cfg = CosmicConfig()
    monkeypatch.setattr(CosmicConfig, "resolved_binaries", lambda self: {})
    return cfg


def test_v100_recommendation(linux_host, monkeypatch):
    hw = fixture_hw("2786", "1DB5")
    def status():
        return plugins.get_volta_revive_status(hw, linux_host, "linux")
    current = status()
    assert current["recommendation"] == "recommended" and current["can_install"] and current["plan_id"]
    assert "V100" in current["gpu_name"] and not current["required"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert not status()["can_install"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert status()["can_install"]
    monkeypatch.setattr(plugins.platform, "libc_ver", lambda: ("glibc", "2.31"))
    assert not status()["can_install"]


@pytest.mark.parametrize("case", ["root","old","open","unknown","partial","nonvolta","gv100","disabled","other","arch","remote","occupied"])
def test_v100_no_offer_if_unsuitable(case, linux_host, tmp_path, monkeypatch):
    hw = fixture_hw({"nonvolta":"2206","gv100":"1DBA"}.get(case,"1DB5"))
    if case == "root": monkeypatch.setattr(plugins.os, "geteuid", lambda: 0)
    if case == "arch": monkeypatch.setattr(plugins.platform, "machine", lambda: "arm64")
    if case == "old": hw["driver_version"] = "550.9"
    if case == "open": hw["nvidia_kernel_flavor"] = "open"
    if case == "unknown": hw["nvidia_kernel_flavor"] = None
    if case == "partial": hw["gpu_inventory_complete"] = False
    if case == "disabled": linux_host.volta_revive_enabled = False
    if case == "occupied": (tmp_path / "volta").mkdir()
    if case == "other": monkeypatch.setattr(plugins.platform,"system",lambda: "Windows")
    if case == "remote":
        r = plugins.install_addon("volta_revive", linux_host, "linux", is_remote=True, driver_plan="stale")
        assert not r["ok"] and not r["can_install"]
        return
    status = plugins.get_volta_revive_status(hw, linux_host, "linux")
    assert not status["can_install"] and not status["plan_id"]
    assert status["recommendation"] != "recommended"


@pytest.mark.parametrize("case", ["ok","stale","changed","duplicate","failed"])
def test_volta_confirmed_plan_rechecked(case, linux_host, tmp_path, monkeypatch):
    hw = fixture_hw("1DB5")
    plan = plugins.get_volta_revive_status(hw, linux_host, "linux")["plan_id"]
    monkeypatch.setattr(plugins, "get_hardware_snapshot", lambda force: hw if force else None)
    called = []
    def install(root, progress, recheck):
        assert root == tmp_path
        called.append(root)
        recheck()
        if case == "changed": hw["gpus"][0]["gpu_uuid"] = "GPU-new"
        if case == "failed": raise OSError("internal URL")
        if case == "duplicate": assert not plugins.install_addon("volta_revive",linux_host,"linux",driver_plan=plan)["ok"]
        progress(90, "check")
        recheck()
    monkeypatch.setattr(plugins,"install_volta",install)
    if case == "stale": hw["driver_version"] = "580.2"
    with mock.patch.object(plugins.threading, "Thread") as thread:
        thread.side_effect = lambda target, **kw: mock.Mock(start=target)
        r = plugins.install_addon("volta_revive",linux_host,"linux",driver_plan=plan)
    if case == "stale":
        assert not r["ok"] and not called
    else:
        assert r["ok"] and len(called) == 1
        result = plugins.ADDON_TASKS.get(r["task"]["id"])
        assert result["status"] == ("failed" if case in ("failed","changed") else "completed")
        assert not result["reboot_required"] and "internal URL" not in str(result)


@pytest.mark.parametrize("ids,tier", [(("2206",),"recommended"),(("2786",),"experimental"),
                                     (("2206","2786"),"experimental"),(("2206","1DB5"),""),
                                     (("2C02",),""),(("2206","2C02"),"")])
def test_unlock_suggests_compatible_hosts_only(linux_host, ids, tier):
    with mock.patch.object(plugins.os.path, "exists", return_value=False), \
         mock.patch.object(plugins.os.path, "isfile", return_value=False), \
         mock.patch.object(plugins.subprocess, "check_output", return_value=""):
        result = plugins.get_gpu_unlock_status(fixture_hw(*ids,flavor="open"),"linux")
        assert result["recommendation"] == tier
        assert not result["can_install"] and not result["required"]


def test_only_assigned_v100_is_named_and_approved(linux_host, monkeypatch):
    hw = fixture_hw("1DBA", "1DB5", "1DB5")
    hw["gpus"][1]["name"] = "Tesla V100-PCIe-16GB"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    offer = plugins.get_volta_revive_status(hw, linux_host, "linux")
    assert offer["can_install"] and offer["gpu_name"] == hw["gpus"][2]["name"]
    hw["gpus"][0]["gpu_uuid"] = "GPU-Replaced"
    assert plugins.get_volta_revive_status(hw, linux_host, "linux")["plan_id"] != offer["plan_id"]


def test_failed_start_has_no_stuck_volta_task(linux_host, monkeypatch):
    hw = fixture_hw("1DB5")
    plan = plugins.get_volta_revive_status(hw, linux_host, "linux")["plan_id"]
    monkeypatch.setattr(plugins, "get_hardware_snapshot", lambda force: hw)
    tasks = plugins.AddonTaskManager()
    monkeypatch.setattr(plugins, "ADDON_TASKS", tasks)
    with mock.patch.object(plugins.threading, "Thread", side_effect=RuntimeError("busy")):
        result = plugins.install_addon("volta_revive", linux_host, "linux", driver_plan=plan)
    assert not result["ok"] and not plugins._VOLTA_LOCK.locked()
    assert tasks.list_recent()[0]["status"] == "failed"
