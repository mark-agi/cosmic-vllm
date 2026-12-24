"""R3 unit tests: 11-tool cross-OS installer matrix, DCGM/GPU-Burn fixes, de-branding, and GPU Unlock DKMS."""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from cosmicvllm import __version__, drivers, gpu_diagnostic_addons as diag, plugins, remote_access
from cosmicvllm.config import CosmicConfig


ELEVEN_TOOL_IDS = (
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
)
UNIFIED_KEYS = {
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


def _sync_threads(monkeypatch):
    monkeypatch.setattr(plugins.threading, "Thread", lambda target, **kw: mock.Mock(start=target))


@pytest.mark.parametrize("edition", ["linux", "macos", "windows"])
def test_11_tool_matrix_unified_schema_across_all_os(monkeypatch, tmp_path, edition):
    monkeypatch.setattr(plugins, "default_runtimes_dir", lambda: tmp_path)
    monkeypatch.setattr(diag, "probe_dcgm_status", lambda: {
        "installed": False, "binary": None, "version": None, "service_active": False, "persistence_mode_enabled": None
    })
    monkeypatch.setattr(plugins, "_detect_todesk", lambda ed: {"installed": False, "running": False, "binary": None, "version": None, "note": "ToDesk"})
    monkeypatch.setattr(plugins, "get_tailscale_status", lambda cfg: {"installed": False, "connected": False, "binary": None, "version": None, "ip": None, "note": "Tailscale"})
    monkeypatch.setattr(plugins, "_detect_chatgpt_desktop", lambda ed: (False, None, None))
    monkeypatch.setattr(plugins, "_detect_cc_switch", lambda ed: (False, None, None))
    monkeypatch.setattr(plugins, "_detect_antigravity", lambda ed: (False, None, None))
    monkeypatch.setattr(plugins, "_find_cli_binary", lambda *names, **kw: None)
    monkeypatch.setattr(plugins, "_probe_cli_version", lambda *a, **kw: None)
    monkeypatch.setattr(plugins.shutil, "which", lambda name, path=None: None)

    cfg = CosmicConfig()
    monkeypatch.setattr(CosmicConfig, "resolved_binaries", lambda self: {})
    tools = plugins.get_companion_tools(cfg, edition=edition, hw={})
    by_id = {t["id"]: t for t in tools}

    for tid in ELEVEN_TOOL_IDS:
        assert tid in by_id, f"Missing tool {tid} for {edition}"
        assert UNIFIED_KEYS <= set(by_id[tid].keys()), f"Missing unified keys on {tid}: {UNIFIED_KEYS - set(by_id[tid].keys())}"

    assert "cosmic_bots" in by_id
    assert "chatgpt_codex" in by_id
    assert by_id["cosmic"]["version"] == __version__
    assert by_id["dcgm"]["platform_supported"] is (edition == "linux")

    addons = plugins.get_addons(cfg, {"gpus": [], "ram": {"total_gib": 32, "available_gib": 16}}, edition=edition)
    for addon in addons:
        assert UNIFIED_KEYS <= set(addon.keys()), f"Missing unified keys on addon {addon.get('id')}"


def test_dcgm_probe_and_repair_explicitly_requeries_persistence_mode(monkeypatch):
    monkeypatch.setattr(diag.shutil, "which", lambda cmd, path=None: f"/usr/bin/{cmd}")
    monkeypatch.setattr(diag, "_authorize_apt", lambda cmd, prog, **kw: None)
    monkeypatch.setattr(diag, "dcgm_gpu_ids", lambda: {"GPU-0": 0})

    # 1. Fail if nvidia-smi persistence_mode remains Disabled after repair
    monkeypatch.setattr(
        diag.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "Disabled\n", ""),
    )
    with pytest.raises(diag.InstallError, match="Disabled"):
        diag.repair_dcgm(lambda p, m: None)

    # 2. Succeed when nvidia-smi persistence_mode reports Enabled on all GPUs
    diag._CHECKS["dcgm"] = ("old", 0.0, "stale")
    monkeypatch.setattr(
        diag.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "Enabled\nEnabled\n", ""),
    )
    diag.repair_dcgm(lambda p, m: None)
    assert "dcgm" not in diag._CHECKS

    # 3. probe_dcgm_status aggregates dcgmi + systemctl + persistence_mode + version
    def fake_probe_run(cmd, **kw):
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "DCGM Version: 4.2.3\n", "")
        if "is-active" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "active\n", "")
        if "--query-gpu=persistence_mode" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "Enabled\n", "")
        return subprocess.CompletedProcess(cmd, 1, "", "")

    monkeypatch.setattr(diag.subprocess, "run", fake_probe_run)
    status = diag.probe_dcgm_status()
    assert status["installed"] is True
    assert status["version"] == "4.2.3"
    assert status["service_active"] is True
    assert status["persistence_mode_enabled"] is True


def test_gpu_burn_permissions_prebuilt_and_cross_os_probes(monkeypatch, tmp_path):
    if os.name == "posix":
        root = tmp_path / "runtimes"
        root.mkdir(mode=0o775)
        folder = root / "gpu-burn"
        folder.mkdir(mode=0o775)
        os.chmod(folder, 0o775)
        exe = folder / "gpu_burn"
        exe.write_bytes(b"\x7fELF-burn")
        exe.chmod(0o755)
        fatbin = folder / "compare.fatbin"
        fatbin.write_bytes(b"fatbin-data")
        fatbin.chmod(0o664)
        manifest = diag._build_manifest(folder)
        stamp = folder / "factory-build.json"
        stamp.write_text(json.dumps(manifest))
        stamp.chmod(0o664)
        assert diag.verified_burn_dir(root) == folder

        # World-writable must still be rejected
        folder.chmod(0o777)
        assert diag.verified_burn_dir(root) is None
        folder.chmod(0o775)

        # Prebuilt fallback stages & verifies without needing nvcc
        prebuilt = tmp_path / "prebuilt_burn"
        prebuilt.mkdir()
        (prebuilt / "gpu_burn").write_bytes(b"\x7fELF-prebuilt")
        (prebuilt / "gpu_burn").chmod(0o755)
        (prebuilt / "compare.fatbin").write_bytes(b"prebuilt-fatbin")
        (prebuilt / "factory-build.json").write_text(json.dumps(diag._build_manifest(prebuilt)))
        monkeypatch.setenv("COSMIC_GPU_BURN_PREBUILT_DIR", str(prebuilt))
        dest_root = tmp_path / "dest_rt"
        monkeypatch.setattr(diag.shutil, "disk_usage", lambda p: mock.Mock(free=512 * 1024**2))
        monkeypatch.setattr(diag, "_publish", lambda folder, dest: folder.rename(dest))
        diag.install_burn(dest_root, (diag.BURN_REV, "", 75, False, ""), lambda **kw: None, lambda p, m: None)
        assert diag.verified_burn_dir(dest_root) == dest_root / "gpu-burn"

    # Windows probe detects windows_burn / cosmic-gpu-burn.exe without torch/cupy
    monkeypatch.setattr(diag.importlib.util, "find_spec", lambda name: object() if name == "cosmicvllm.windows_burn" else None)
    win_probe = diag.probe_gpu_burn_status({"gpus": [{"name": "RTX 4090"}]}, tmp_path, "windows")
    assert win_probe["platform_supported"] is True
    assert win_probe["installed"] is True
    assert win_probe["install_method"] == "builtin_windows_cuda"

    # macOS Apple Silicon probe reports Metal limited support cleanly
    mac_probe = diag.probe_gpu_burn_status({"is_apple_silicon": True}, tmp_path, "macos")
    assert mac_probe["platform_supported"] is True
    assert mac_probe["install_method"] == "builtin_metal"
    assert "Metal" in mac_probe["status_label"]


def test_todesk_and_tailscale_detection_and_installers(monkeypatch, tmp_path):
    _sync_threads(monkeypatch)
    monkeypatch.setattr(plugins, "ADDON_TASKS", plugins.AddonTaskManager())
    monkeypatch.setattr(plugins, "default_data_dir", lambda: tmp_path)
    cfg = CosmicConfig()

    # Windows ToDesk silent installer
    monkeypatch.setattr(plugins.platform, "system", lambda: "Windows")
    monkeypatch.setattr(plugins, "_download_file", lambda url, dest, **kw: dest.write_bytes(b"MZ_FAKE_PE") or dest)
    monkeypatch.setattr(plugins, "_detect_todesk", lambda ed: {"installed": True, "running": False, "binary": r"C:\Program Files\ToDesk\ToDesk.exe", "version": None, "note": "ok"})
    win_runs = []
    monkeypatch.setattr(plugins.subprocess, "run", lambda cmd, **kw: win_runs.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(plugins.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    res_td_win = plugins.install_companion_tool("todesk", cfg, edition="windows")
    assert res_td_win["ok"] and any("/S" in c for c in win_runs)
    assert plugins.ADDON_TASKS.get(res_td_win["task"]["id"])["status"] == "completed"

    # Linux ToDesk with sudo_password downloads .deb and runs dpkg -i
    monkeypatch.setattr(plugins.platform, "system", lambda: "Linux")
    monkeypatch.setattr(plugins.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(plugins.shutil, "which", lambda name: "/usr/bin/dpkg" if name == "dpkg" else None)

    class FakeResp:
        def __init__(self, text: str):
            self._data = text.encode("utf-8")
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return self._data

    monkeypatch.setattr(plugins.urllib.request, "urlopen", lambda req, timeout=20: FakeResp('<a href="https://dl.todesk.com/linux/todesk-v4.7.2.0-amd64.deb">deb</a>'))
    monkeypatch.setattr(plugins, "_download_file", lambda url, dest, **kw: dest.write_bytes(b"!<arch>\ndeb") or dest)
    priv_cmds = []
    monkeypatch.setattr(plugins, "_run_privileged_stream", lambda cmd, tid, **kw: priv_cmds.append(cmd) or 0)
    res_td_linux = plugins.install_companion_tool("todesk", cfg, edition="linux", sudo_password="pw")
    assert res_td_linux["ok"] and any("/usr/bin/dpkg" in c for c in priv_cmds)
    assert plugins.ADDON_TASKS.get(res_td_linux["task"]["id"])["status"] == "completed"

    # Tailscale Linux install.sh + status --json
    ts_cmds = []
    monkeypatch.setattr(plugins, "_can_sudo_nopasswd", lambda: True)
    monkeypatch.setattr(plugins, "_run_privileged_stream", lambda cmd, tid, **kw: ts_cmds.append(cmd) or 0)
    monkeypatch.setattr(plugins, "get_tailscale_status", lambda c: {"installed": True, "connected": True, "version": "1.80.0", "ip": "100.64.0.2"})
    res_ts = plugins.install_companion_tool("tailscale", cfg, edition="linux")
    assert res_ts["ok"] and any("tailscale.com/install.sh" in " ".join(c) for c in ts_cmds)
    assert plugins.ADDON_TASKS.get(res_ts["task"]["id"])["status"] == "completed"


def test_npm_and_github_and_app_installers(monkeypatch, tmp_path):
    _sync_threads(monkeypatch)
    monkeypatch.setattr(plugins, "ADDON_TASKS", plugins.AddonTaskManager())
    monkeypatch.setattr(plugins, "default_data_dir", lambda: tmp_path)
    cfg = CosmicConfig()

    # 1. Missing npm prerequisite error for Codex CLI
    monkeypatch.setattr(plugins.shutil, "which", lambda name, path=None: None)
    res_no_npm = plugins.install_companion_tool("codex", cfg, edition="linux")
    assert res_no_npm["ok"] is False and res_no_npm["missing_prerequisite"] == "node_npm"

    # 2. npm primary fails -> npmmirror fallback succeeds for Codex, Claude Code, Open Codex
    monkeypatch.setattr(plugins.shutil, "which", lambda name, path=None: f"/usr/bin/{name}" if name == "npm" else None)
    npm_calls = []

    def fake_npm_run(cmd, **kw):
        npm_calls.append(cmd)
        if any("npmmirror" in arg for arg in cmd):
            return subprocess.CompletedProcess(cmd, 0, "added 1 package", "")
        return subprocess.CompletedProcess(cmd, 1, "", "network timeout")

    monkeypatch.setattr(plugins.subprocess, "run", fake_npm_run)
    monkeypatch.setattr(plugins, "_find_cli_binary", lambda *names, **kw: f"/usr/local/bin/{names[0]}")
    monkeypatch.setattr(plugins, "_probe_cli_version", lambda *a, **kw: "1.2.3")
    for tid, pkg in (("codex", "@openai/codex"), ("claude_code", "@anthropic-ai/claude-code"), ("open_codex", "opencode-ai")):
        res = plugins.install_companion_tool(tid, cfg, edition="linux")
        assert res["ok"] is True
        task = plugins.ADDON_TASKS.get(res["task"]["id"])
        assert task["status"] == "completed"
        assert any(pkg in c and any("npmmirror" in x for x in c) for c in npm_calls)

    # 3. CC Switch GitHub release + GITHUB_MIRRORS proxy fallback
    monkeypatch.setattr(plugins.platform, "system", lambda: "Linux")
    monkeypatch.setattr(plugins, "_fetch_github_release_asset", lambda repo, ed: ("cc-switch.AppImage", "https://github.com/farion1231/cc-switch/releases/download/v1.0/cc-switch.AppImage"))
    dl_urls = []

    def fake_download(url, dest, **kw):
        dl_urls.append(url)
        if not url.startswith("https://gh-proxy.org/"):
            raise OSError("direct blocked")
        dest.write_bytes(b"\x7fELF-appimage")
        return dest

    monkeypatch.setattr(plugins, "_download_file", fake_download)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    res_cc = plugins.install_companion_tool("cc_switch", cfg, edition="linux")
    assert res_cc["ok"] is True
    assert plugins.ADDON_TASKS.get(res_cc["task"]["id"])["status"] == "completed"
    assert any(u.startswith("https://gh-proxy.org/") for u in dl_urls)

    # 4. Antigravity & ChatGPT macOS brew install
    monkeypatch.setattr(plugins.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(plugins.shutil, "which", lambda name, path=None: "/opt/homebrew/bin/brew" if name == "brew" else None)
    monkeypatch.setattr(plugins, "_detect_antigravity", lambda ed: (True, "/Applications/Antigravity.app", "1.0.0"))
    monkeypatch.setattr(plugins, "_detect_chatgpt_desktop", lambda ed: (True, "/Applications/ChatGPT.app", "1.2026"))
    brew_cmds = []
    monkeypatch.setattr(plugins.subprocess, "run", lambda cmd, **kw: brew_cmds.append(cmd) or subprocess.CompletedProcess(cmd, 0, "ok", ""))
    res_ag = plugins.install_companion_tool("antigravity", cfg, edition="macos")
    res_gpt = plugins.install_companion_tool("chatgpt", cfg, edition="macos")
    assert plugins.ADDON_TASKS.get(res_ag["task"]["id"])["status"] == "completed"
    assert plugins.ADDON_TASKS.get(res_gpt["task"]["id"])["status"] == "completed"
    assert any("antigravity" in c for c in brew_cmds)
    assert any("chatgpt" in c for c in brew_cmds)

    # 5. Cosmic update check & cosmic_bots preservation
    class ManifestResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return json.dumps({"version": "4.9.0", "linux": "https://cosmicagi.cn/dl/linux"}).encode()

    monkeypatch.setattr(plugins.urllib.request, "urlopen", lambda req, timeout=4: ManifestResp())
    res_cosmic = plugins.install_companion_tool("cosmic", cfg, edition="linux")
    assert res_cosmic["ok"] is True and res_cosmic["update_available"] is True and res_cosmic["latest_version"] == "4.9.0"
    res_bots = plugins.install_companion_tool("cosmic_bots", cfg, edition="linux")
    assert res_bots["ok"] is True and "cosmicagi.cn" in res_bots["open_url"]


def test_debrand_volta_and_m3_files():
    for path in (
        Path(plugins.__file__),
        Path(diag.__file__),
        Path(drivers.__file__),
        Path(remote_access.__file__),
    ):
        text = path.read_text(encoding="utf-8")
        assert "Volta Forever" not in text, f"Found Volta Forever in {path.name}"
    vr = plugins.get_volta_revive_status({"gpus": [], "bare_gpus": []}, edition="linux")
    assert vr["name"] == "Cosmic Volta 兼容加速"


def test_gpu_unlock_dkms_probe_and_install_and_rollback_hash_sync(monkeypatch, tmp_path):
    _sync_threads(monkeypatch)
    monkeypatch.setattr(plugins, "ADDON_TASKS", plugins.AddonTaskManager())
    assert plugins._rollback_source() is not None

    gpu = {"index": 0, "name": "RTX 3080", "device_hex": "2206", "gpu_uuid": "GPU-3080", "compute_available": True, "gpu_unlock_supported": True, "gpu_unlock_status": "Stable"}
    hw = {"gpus": [gpu], "bare_gpus": [gpu], "gpu_inventory_complete": True, "driver_version": "580.196.07", "nvidia_kernel_flavor": "open"}

    monkeypatch.setattr(plugins.platform, "system", lambda: "Linux")
    monkeypatch.setattr(plugins.platform, "release", lambda: "6.8.0-test")
    orig_exists = os.path.exists
    orig_isfile = os.path.isfile
    sys_paths = {"/sys/module/gpu_unlock", "/lib/modules/6.8.0-test/build", "/usr/sbin/dkms", "/usr/bin/dkms", "/etc/default/grub", "/usr/sbin/update-grub"}
    monkeypatch.setattr(plugins.os.path, "exists", lambda p: (p == "/lib/modules/6.8.0-test/build") if str(p) in sys_paths else orig_exists(p))
    monkeypatch.setattr(plugins.os.path, "isfile", lambda p: (p in {"/usr/sbin/dkms", "/etc/default/grub", "/usr/sbin/update-grub"}) if str(p) in sys_paths else orig_isfile(p))
    monkeypatch.setattr(plugins.subprocess, "check_output", lambda *a, **kw: "")

    st_ready = plugins.get_gpu_unlock_status(hw, edition="linux")
    assert st_ready["can_install"] is True and st_ready["plan_id"]
    assert st_ready["prerequisites"]["dkms"] is True
    assert st_ready["prerequisites"]["linux_headers"] is True
    assert st_ready["prerequisites"]["nvidia_kernel_flavor_open"] is True
    assert st_ready["prerequisites"]["grub_backup_ready"] is True

    # Missing headers blocks can_install cleanly
    monkeypatch.setattr(plugins.os.path, "exists", lambda p: False if str(p) in sys_paths else orig_exists(p))
    st_no_hdr = plugins.get_gpu_unlock_status(hw, edition="linux")
    assert st_no_hdr["can_install"] is False and "linux-headers" in st_no_hdr["status_label"]

    # Restore headers and exercise install_addon("gpu_unlock") with SHA-256 verified archive
    monkeypatch.setattr(plugins.os.path, "exists", lambda p: (p == "/lib/modules/6.8.0-test/build") if str(p) in sys_paths else orig_exists(p))
    monkeypatch.setattr(plugins, "get_hardware_snapshot", lambda force=True: hw)
    monkeypatch.setattr(plugins, "_can_sudo_nopasswd", lambda: True)

    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as tf:
        dkms_conf = b'PACKAGE_NAME="gpu-unlock"\nPACKAGE_VERSION="2.0.0"\n'
        info = tarfile.TarInfo("gpu-unlock-test/kernel/gpu_unlock/dkms.conf")
        info.size = len(dkms_conf)
        tf.addfile(info, io.BytesIO(dkms_conf))
    raw_tar = archive_bytes.getvalue()
    monkeypatch.setattr(plugins, "_GPU_UNLOCK_ARCHIVE_SHA256", hashlib.sha256(raw_tar).hexdigest())
    archive_file = tmp_path / "gpu-unlock.tar.gz"
    archive_file.write_bytes(raw_tar)
    monkeypatch.setenv("COSMIC_GPU_UNLOCK_ARCHIVE", str(archive_file))

    ran_cmds = []
    monkeypatch.setattr(plugins, "_run_privileged_stream", lambda cmd, tid, **kw: ran_cmds.append(cmd) or 0)
    res = plugins.install_addon("gpu_unlock", CosmicConfig(), edition="linux", driver_plan=st_ready["plan_id"])
    assert res["ok"] is True
    task = plugins.ADDON_TASKS.get(res["task"]["id"])
    assert task["status"] == "completed" and task["reboot_required"] is True
    assert any("install-dkms" in cmd for cmd in ran_cmds)


def test_remote_access_host_only_companion_install():
    assert "/api/plugins/companion-install" in remote_access.HOST_ONLY
    assert remote_access.local_only("/api/plugins/companion-install", "POST") is True
    assert remote_access.local_only("/api/addons/install", "POST") is True


def test_gpu_unlock_install_dkms_grub_backup_and_restore_on_failure(tmp_path):
    script = plugins._rollback_source()
    assert script
    helper = script.split("install-dkms)", 1)[1].split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    ns = {"__name__": "test"}
    exec(compile(helper, "<install-dkms>", "exec"), ns)

    grub = tmp_path / "grub"
    generated = tmp_path / "grub.cfg"
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "dkms.conf").write_text('PACKAGE_NAME="gpu-unlock"\nPACKAGE_VERSION="2.0.0"\n')
    original = 'GRUB_TIMEOUT=5\nGRUB_CMDLINE_LINUX_DEFAULT="quiet module_blacklist=gpu_unlock splash"\n'
    grub.write_text(original)
    grub.chmod(0o644)
    generated.write_text("linux /vmlinuz quiet gpu_unlock.targets=all splash\n")

    real_stat = Path.stat

    def test_stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        if path == grub:
            return os.stat_result(st[:4] + (0,) + st[5:])
        return st

    orig_path = ns["Path"]

    def fake_path(p):
        if p == "/usr/src/gpu-unlock-2.0.0":
            return orig_path(tmp_path / "usr_src_gpu_unlock")
        return orig_path(p)

    ns["Path"] = fake_path
    with mock.patch.object(Path, "stat", test_stat), mock.patch.object(subprocess, "run") as run_mock:
        run_mock.side_effect = [
            subprocess.CompletedProcess([], 0, "", ""),  # dkms status
            subprocess.CompletedProcess([], 0, "", ""),  # dkms add
            subprocess.CompletedProcess([], 0, "", ""),  # dkms build
            subprocess.CompletedProcess([], 0, "", ""),  # dkms install
            subprocess.CompletedProcess([], 0, "", ""),  # update-grub
        ]
        ns["install_dkms_and_grub"](src_dir, grub, generated)
        assert "gpu_unlock.targets=all" in grub.read_text()
        assert "module_blacklist=" not in grub.read_text()
        assert next(tmp_path.glob("cosmic-grub-*/original")).read_text() == original

    # If grub.cfg lacks gpu_unlock.targets=all after update-grub, original GRUB is restored
    grub.write_text(original)
    generated.write_text("linux /vmlinuz quiet splash\n")
    with mock.patch.object(Path, "stat", test_stat), mock.patch.object(subprocess, "run") as run_mock:
        run_mock.return_value = subprocess.CompletedProcess([], 0, "", "")
        with pytest.raises(ValueError, match="gpu_unlock.targets=all"):
            ns["install_dkms_and_grub"](src_dir, grub, generated)
        assert grub.read_text() == original


def test_windows_chatgpt_appx_winget_and_tailscale_msi_and_claude_script(monkeypatch, tmp_path):
    _sync_threads(monkeypatch)
    monkeypatch.setattr(plugins, "ADDON_TASKS", plugins.AddonTaskManager())
    monkeypatch.setattr(plugins, "default_data_dir", lambda: tmp_path)
    monkeypatch.setattr(plugins.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    cfg = CosmicConfig()

    # Windows ChatGPT AppX detection & winget install
    monkeypatch.setattr(plugins.platform, "system", lambda: "Windows")
    monkeypatch.setattr(plugins.os.path, "exists", lambda p: False)
    monkeypatch.setattr(plugins.shutil, "which", lambda name, path=None: f"{name}.exe" if name in {"powershell", "winget"} else None)
    monkeypatch.setattr(
        plugins.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "1.2026.55.0\n", ""),
    )
    ok_gpt, binary_gpt, ver_gpt = plugins._detect_chatgpt_desktop("windows")
    assert ok_gpt is True and binary_gpt == "OpenAI.ChatGPT-Desktop" and ver_gpt == "1.2026.55.0"

    res_gpt_win = plugins.install_companion_tool("chatgpt", cfg, edition="windows")
    assert res_gpt_win["ok"] is True
    assert plugins.ADDON_TASKS.get(res_gpt_win["task"]["id"])["status"] == "completed"

    # Windows Tailscale MSI silent install
    msi_calls = []
    monkeypatch.setattr(plugins, "_download_file", lambda url, dest, **kw: dest.write_bytes(b"MSI") or dest)
    monkeypatch.setattr(plugins, "get_tailscale_status", lambda c: {"installed": True, "connected": False, "version": "1.80.0", "ip": None})
    monkeypatch.setattr(
        plugins.subprocess,
        "run",
        lambda cmd, **kw: msi_calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    res_ts_win = plugins.install_companion_tool("tailscale", cfg, edition="windows")
    assert res_ts_win["ok"] is True
    assert plugins.ADDON_TASKS.get(res_ts_win["task"]["id"])["status"] == "completed"
    assert any("msiexec" in c and "/qn" in c for c in msi_calls)

    # Linux Claude Code official install.sh fallback when npm is absent
    monkeypatch.setattr(plugins.platform, "system", lambda: "Linux")
    monkeypatch.setattr(plugins.shutil, "which", lambda name, path=None: "/usr/bin/curl" if name == "curl" else None)
    sh_calls = []
    monkeypatch.setattr(
        plugins.subprocess,
        "run",
        lambda cmd, **kw: sh_calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    monkeypatch.setattr(plugins, "_find_cli_binary", lambda *names, **kw: "/home/u/.local/bin/claude")
    monkeypatch.setattr(plugins, "_probe_cli_version", lambda *a, **kw: "2.1.0")
    res_cc_sh = plugins.install_companion_tool("claude_code", cfg, edition="linux")
    assert res_cc_sh["ok"] is True
    assert plugins.ADDON_TASKS.get(res_cc_sh["task"]["id"])["status"] == "completed"
    assert any("claude.ai/install.sh" in " ".join(c) for c in sh_calls)


def test_cc_switch_rejects_path_traversal_and_non_https_and_handles_win_msi(monkeypatch, tmp_path):
    _sync_threads(monkeypatch)
    monkeypatch.setattr(plugins, "ADDON_TASKS", plugins.AddonTaskManager())
    monkeypatch.setattr(plugins, "default_data_dir", lambda: tmp_path)
    monkeypatch.setattr(plugins.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    cfg = CosmicConfig()

    # 1. _fetch_github_release_asset rejects ../../evil.exe, ..\..\evil.exe, file:// and http:// URLs
    payload = {
        "assets": [
            {"name": "../../evil.exe", "browser_download_url": "https://github.com/farion1231/cc-switch/releases/download/v1/evil.exe"},
            {"name": r"..\..\evil2.exe", "browser_download_url": "https://github.com/farion1231/cc-switch/releases/download/v1/evil2.exe"},
            {"name": "cc-switch-file.exe", "browser_download_url": "file:///etc/passwd"},
            {"name": "cc-switch-http.exe", "browser_download_url": "http://example.com/cc-switch.exe"},
        ]
    }

    class FakeApiResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return json.dumps(payload).encode()

    monkeypatch.setattr(plugins.urllib.request, "urlopen", lambda req, timeout=15: FakeApiResp())
    assert plugins._fetch_github_release_asset("farion1231/cc-switch", "windows") is None

    # 2. _download_file and _download_via_github_mirrors reject file:// and http:// directly
    for bad_url in ("file:///etc/passwd", "http://example.com/a.exe"):
        with pytest.raises(ValueError, match="HTTPS"):
            plugins._download_file(bad_url, tmp_path / "x.exe")
        with pytest.raises(ValueError, match="HTTPS"):
            plugins._download_via_github_mirrors(bad_url, tmp_path / "x.exe")

    # 3. install_companion_tool("cc_switch") rejects path traversal & non-HTTPS even if _fetch_github_release_asset mocked
    monkeypatch.setattr(plugins.platform, "system", lambda: "Windows")
    for bad_asset in (
        ("../../evil.exe", "https://github.com/farion1231/cc-switch/releases/download/v1/evil.exe"),
        ("cc-switch.exe", "file:///tmp/evil.exe"),
        ("cc-switch.exe", "http://evil.example/cc-switch.exe"),
    ):
        monkeypatch.setattr(plugins, "_fetch_github_release_asset", lambda repo, ed, item=bad_asset: item)
        res_bad = plugins.install_companion_tool("cc_switch", cfg, edition="windows")
        assert plugins.ADDON_TASKS.get(res_bad["task"]["id"])["status"] == "failed"

    # 4. Windows .exe without PE MZ header fails before execution
    monkeypatch.setattr(plugins, "_fetch_github_release_asset", lambda repo, ed: ("cc-switch.exe", "https://github.com/farion1231/cc-switch/releases/download/v1/cc-switch.exe"))
    monkeypatch.setattr(plugins, "_download_via_github_mirrors", lambda url, dest, **kw: dest.write_bytes(b"NOT_PE") or dest)
    res_bad_pe = plugins.install_companion_tool("cc_switch", cfg, edition="windows")
    assert plugins.ADDON_TASKS.get(res_bad_pe["task"]["id"])["status"] == "failed"

    # 5. Windows .msi installs cleanly via msiexec /i <dest> /qn /norestart
    msi_cmds = []
    monkeypatch.setattr(plugins, "_fetch_github_release_asset", lambda repo, ed: ("cc-switch.msi", "https://github.com/farion1231/cc-switch/releases/download/v1/cc-switch.msi"))
    monkeypatch.setattr(plugins, "_download_via_github_mirrors", lambda url, dest, **kw: dest.write_bytes(b"MSI") or dest)
    monkeypatch.setattr(plugins.subprocess, "run", lambda cmd, **kw: msi_cmds.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    res_msi = plugins.install_companion_tool("cc_switch", cfg, edition="windows")
    assert plugins.ADDON_TASKS.get(res_msi["task"]["id"])["status"] == "completed"
    assert any("msiexec" in c and "/qn" in c for c in msi_cmds)


def test_todesk_linux_flags_and_windows_cublas13_discovery(monkeypatch, tmp_path):
    cfg = CosmicConfig()
    monkeypatch.setattr(plugins, "_detect_todesk", lambda ed: {"installed": False, "running": False, "binary": None, "version": None, "note": "ToDesk"})
    monkeypatch.setattr(plugins, "_can_sudo_nopasswd", lambda: False)
    tools = {t["id"]: t for t in plugins.get_companion_tools(cfg, edition="linux", hw={})}
    assert tools["todesk"]["can_auto_install"] is True

    # Invalid sudo_password returns ok=False and needs_sudo_password=True
    monkeypatch.setattr(plugins.platform, "system", lambda: "Linux")
    monkeypatch.setattr(plugins, "_verify_sudo_password", lambda pwd: False)
    res_bad_pwd = plugins.install_companion_tool("todesk", cfg, edition="linux", sudo_password="wrong")
    assert res_bad_pwd["ok"] is False and res_bad_pwd["needs_sudo_password"] is True

    # Windows gpu_burn probe finds cublas64_13.dll inside CUDA_PATH\bin
    import ctypes
    cuda_dir = tmp_path / "cuda13"
    (cuda_dir / "bin").mkdir(parents=True)
    cublas13 = cuda_dir / "bin" / "cublas64_13.dll"
    cublas13.write_bytes(b"MZ")
    monkeypatch.setenv("CUDA_PATH", str(cuda_dir))
    monkeypatch.setattr(diag.platform, "system", lambda: "Windows")
    monkeypatch.setattr(diag.importlib.util, "find_spec", lambda name: object() if name == "cosmicvllm.windows_burn" else None)

    loaded = []

    def fake_windll(name):
        if name == "nvcuda.dll" or name == str(cublas13):
            loaded.append(name)
            return object()
        raise OSError("not on default path")

    monkeypatch.setattr(ctypes, "WinDLL", fake_windll, raising=False)
    probe = diag.probe_gpu_burn_status({}, tmp_path, "windows")
    assert probe["installed"] is True
    assert str(cublas13) in loaded
