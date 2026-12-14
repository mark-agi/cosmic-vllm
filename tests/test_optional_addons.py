"""Public Linux bundle. No privileged operations or network access in these tests."""
import os
from pathlib import Path
import subprocess
from unittest import mock

import pytest

from cosmicvllm import plugins
from cosmicvllm.config import CosmicConfig


@pytest.mark.parametrize("addon", ["volta_revive", "gpu_unlock"])
@pytest.mark.parametrize("remote", [True, False])
def test_no_new_install_even_when_authorized(addon, remote):
    with mock.patch.object(plugins.platform, "system", return_value="Linux"), \
         mock.patch.object(plugins.ADDON_TASKS, "create") as create, \
         mock.patch.object(plugins, "_run_privileged_stream") as privileged, \
         mock.patch.object(plugins.subprocess, "run") as run:
        r = plugins.install_addon(addon, CosmicConfig(), "linux", sudo_password="unused", is_remote=remote)
        assert not r["ok"] and not r["can_install"] and not r.get("needs_sudo_password")
        create.assert_not_called()
        privileged.assert_not_called()
        run.assert_not_called()


def test_optional_addons_do_not_advise_installation():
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
