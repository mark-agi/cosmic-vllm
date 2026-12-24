"""Runtime upgrade behavior, with isolated synthetic environments and no network."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmicvllm import config, runtimes as rt


@pytest.fixture
def managed(monkeypatch, tmp_path):
    for module in (rt, config):
        monkeypatch.setattr(module, "IS_WINDOWS", False)
        monkeypatch.setattr(module, "IS_MACOS", False)
        monkeypatch.setattr(module, "default_runtimes_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "IS_LINUX", True)
    monkeypatch.setattr(config, "default_data_dir", lambda: tmp_path)
    monkeypatch.setattr(rt.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(rt, "_INSTALL_STATE", {})
    monkeypatch.delenv("COSMIC_TURBO_BIN", raising=False)
    monkeypatch.delenv("COSMIC_COMPRESS_BIN", raising=False)
    return tmp_path


def write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def ft(root, version):
    write(root / f"lib/python3.12/site-packages/freetoken-{version}.dist-info/METADATA",
          f"Name: freetoken\nVersion: {version}\n")
    return write(root / "bin/ft", version)


def strata(root, version):
    write(root / ".verified", version)
    write(root / "control/python/bin/python3")
    write(root / "control/BUNDLE.json", json.dumps({"component": "strata-control", "version": version}))
    write(root / "components/engine" / version / "engine-component.json", json.dumps({"version": version}))
    write(root / "components/engine" / version / "strata")
    return write(root / "control/strata.py", version)


def immediate(monkeypatch):
    class Worker:
        def __init__(self, *, target, **kwargs):
            self.start = target

    monkeypatch.setattr(rt.threading, "Thread", Worker)
    monkeypatch.setattr(rt, "get_hardware_snapshot", lambda **kw: {})
    monkeypatch.setattr(rt, "_ensure_base_core_locked", lambda *args: None)


def test_local_turbo_version_checks_do_not_spawn_or_download(managed, monkeypatch):
    monkeypatch.setattr(rt.subprocess, "run", lambda *a, **kw: pytest.fail("spawned process"))
    monkeypatch.setattr(rt, "_download_stream", lambda *a, **kw: pytest.fail("downloaded file"))
    old = ft(managed / "turbo", "0.2.2+g9866a699f")
    info = rt.dedicated_update_info("cosmic_turbo", str(old))
    assert info["installed_version"] == "0.2.2+g9866a699f"
    assert info["managed"] and info["update_available"] and info["target_version"] == rt._FT_RELEASE
    assert not rt.dedicated_update_info("cosmic_turbo", None)["update_available"]
    ft(managed / "turbo", "0.2.6")
    assert not rt.dedicated_update_info("cosmic_turbo", str(old))["update_available"]  # ambiguous
    for invalid in ("broken", "1.0a", "0.2.5rc1", "1" * 5000):
        assert not rt._version_tuple(invalid)


@pytest.mark.parametrize("version", [rt._FT_RELEASE, "0.2.11", "1.0.0+custom"])
def test_newer_or_same_turbo_kept(managed, monkeypatch, version):
    binary = ft(managed / "turbo", version)
    monkeypatch.setattr(rt, "_install_cosmic_turbo_dedicated", lambda *args: pytest.fail("reinstalled"))
    r = rt.install_engine_async("cosmic_turbo", config.CosmicConfig())
    assert r["ok"] and r["state"]["status"] == "completed" and version in r["state"]["message"]
    assert binary.read_text() == version


def test_turbo_activation_only_after_success_and_reloads(managed, monkeypatch):
    previous = ft(managed / "turbo", "0.2.2")
    immediate(monkeypatch)
    cfg = config.CosmicConfig()
    assert cfg.resolved_binaries()["freetoken"] == str(previous)
    monkeypatch.setattr(rt, "_prepare_turbo_venv", lambda root, hw: str(ft(root, rt._FT_RELEASE)))

    def probe(argv, **kw):
        assert cfg.resolved_binaries()["freetoken"] == str(previous)
        assert argv[1:] == ["serve", "--help"]
        return SimpleNamespace(returncode=0, stdout="--model-path", stderr="")

    monkeypatch.setattr(rt.subprocess, "run", probe)
    r = rt.install_engine_async("cosmic_turbo", cfg)
    assert r["state"]["status"] == "completed"
    active = config.CosmicConfig().resolved_binaries()["freetoken"]
    assert Path(active).read_text() == rt._FT_RELEASE
    assert previous.read_text() == "0.2.2"
    assert not rt.dedicated_update_info("cosmic_turbo", active)["update_available"]


@pytest.mark.parametrize("failure", ["download", "version", "probe", "activate"])
def test_turbo_failure_preserves_active_environment(managed, monkeypatch, failure):
    root = managed / "turbo"
    old = ft(root / "old", "0.2.2")
    (root / "current").symlink_to("old", target_is_directory=True)

    def prepare(build, hw):
        if failure == "download":
            raise RuntimeError("broken package")
        return str(ft(build, "0.2.1" if failure == "version" else rt._FT_RELEASE))

    monkeypatch.setattr(rt, "_prepare_turbo_venv", prepare)
    monkeypatch.setattr(rt.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=int(failure == "probe"), stdout="--model-path", stderr=""))
    if failure == "activate":
        def fail(*args):
            raise OSError("switch failed")
        monkeypatch.setattr(os, "replace", fail)
    with pytest.raises((OSError, RuntimeError)):
        rt._install_cosmic_turbo_dedicated(root, {})
    assert (root / "current/bin/ft").resolve() == old
    assert sorted(p.name for p in root.iterdir()) == ["current", "old"]


def test_external_paths_never_replaced(managed, monkeypatch):
    external_ft = ft(managed / "other", "0.2.2")
    external_st = strata(managed / "custom", "0.1.59")
    cfg = config.CosmicConfig(freetoken_bin=str(external_ft), strata_bin=str(external_st))
    for name, path in [("cosmic_turbo", external_ft), ("cosmic_compress", external_st)]:
        info = rt.dedicated_update_info(name, str(path))
        assert not info["managed"] and not info["update_available"]
        assert "外置" in rt.install_engine_async(name, cfg)["state"]["message"]
    (managed / "turbo").symlink_to(managed / "other", target_is_directory=True)
    assert not rt.dedicated_update_info("cosmic_turbo", str(managed / "turbo/bin/ft"))["managed"]
    with pytest.raises(RuntimeError):
        rt._install_cosmic_turbo_dedicated(managed / "turbo", {})
    assert external_ft.read_text() == "0.2.2"
    assert external_st.read_text() == "0.1.59"


def test_windows_ft_local_only(managed, monkeypatch):
    monkeypatch.setattr(rt, "IS_WINDOWS", True)
    root = managed / "turbo"
    exe = write(root / "Scripts/ft.exe")
    write(root / "Lib/site-packages/freetoken-0.2.2.dist-info/METADATA", "Version: 0.2.2\r\n")
    info = rt.dedicated_update_info("cosmic_turbo", str(exe))
    assert info["installed_version"] == "0.2.2" and not info["update_available"]
    assert "Windows" in info["message"]


def test_strata_reinstall_on_old_managed_release_only(managed, monkeypatch):
    root = managed / "compress"
    controller = strata(root, "0.1.59")
    assert rt.dedicated_ready(str(controller))
    immediate(monkeypatch)
    called = []
    monkeypatch.setattr(rt, "_install_cosmic_compress_dedicated", lambda *args: called.append(args))
    assert rt.dedicated_update_info("cosmic_compress", str(controller))["update_available"]
    rt.install_engine_async("cosmic_compress", config.CosmicConfig())
    assert called and called[0][0] == root
    for version in (rt._STRATA_RELEASE, "0.1.100"):
        strata(root, version)
        info = rt.dedicated_update_info("cosmic_compress", str(controller))
        assert info["installed_version"] == version and not info["update_available"]
        assert rt.install_engine_async("cosmic_compress", config.CosmicConfig())["state"]["status"] == "completed"
    assert len(called) == 1

    # Linux cosmic_universe uses independent _install_cosmic_universe_dedicated
    uni_calls = []
    monkeypatch.setattr(rt, "_install_cosmic_universe_dedicated", lambda *args: uni_calls.append(args))
    r_uni = rt.install_engine_async("cosmic_universe", config.CosmicConfig())
    assert r_uni["state"]["status"] == "completed" and uni_calls and uni_calls[0][0] == managed / "universe"


def test_bad_strata_metadata_does_not_break_listing(managed):
    path = write(managed / "compress/control/strata.py")
    write(path.parent / "BUNDLE.json", "{")
    assert not rt.dedicated_update_info("cosmic_compress", str(path))["update_available"]
    assert not rt.dedicated_ready(str(path))


def test_strata_preserves_previous_install_on_small_disk(managed, monkeypatch):
    root = managed / "compress"
    previous = strata(root, "0.1.59")
    monkeypatch.setattr(rt.shutil, "disk_usage", lambda path: SimpleNamespace(free=4 * 1024**3))
    monkeypatch.setattr(rt, "_download_stream", lambda *a, **kw: pytest.fail("downloaded file"))
    with pytest.raises(RuntimeError, match="5 GiB"):
        rt._install_cosmic_compress_dedicated(root, {})
    assert rt.dedicated_ready(str(previous)) and previous.read_text() == "0.1.59"


def test_retained_controller_sees_original_engine(managed, monkeypatch):
    from cosmicvllm.engines import adapters

    root = managed / "compress"
    strata(root, "0.1.59")
    monkeypatch.setenv("COSMICVLLM_EDITION", "linux")
    monkeypatch.setattr(adapters, "gguf_core_ready", lambda path: False)
    monkeypatch.setattr(adapters, "kt_server_ready", lambda path: False)
    model = {"name": "Qwen3.6-35B-A3B-UD-Q4_K_XL", "path": "test.gguf",
             "format": "gguf", "architecture": "qwen35moe", "is_moe": True}
    spec = adapters.resolve_launch_spec(model, config.CosmicConfig(), 18088, engine_override="strata")
    assert spec.internal_driver == "compress_core"
    assert spec.env["STRATA_COMPONENTS_DIR"] == str(root / "components")


def test_wheel_lock_and_no_automatic_yanked_dependency_override(managed, monkeypatch):
    root = managed / "turbo"
    write(root / "bin/python3")
    monkeypatch.setattr(rt.shutil, "which", lambda exe: "/does-not-exist")
    issued = []
    import hashlib
    payload = b"mock wheel"
    monkeypatch.setitem(rt._FT_WHEELS, 312, ("example", len(payload), hashlib.sha256(payload).hexdigest()))
    monkeypatch.setattr(rt, "_download_stream", lambda url, dst, **kw: dst.write_bytes(payload))

    def fail(args, **kw):
        issued.append(args)
        return SimpleNamespace(stdout=["dependency resolution failed"], wait=lambda timeout: 1)

    monkeypatch.setattr(rt.subprocess, "Popen", fail)
    monkeypatch.setattr(rt.sys, "version_info", SimpleNamespace(major=3, minor=12))
    with pytest.raises(RuntimeError, match="原安装已保留"):
        rt._prepare_turbo_venv(root, {})
    assert len(issued) == 2
    for cmd in issued:
        assert "--only-binary" in cmd and "--no-deps" not in cmd
        assert cmd[-1].endswith("freetoken-0.2.5-cp312-cp312-manylinux_2_27_x86_64.whl")
        assert all("apache-tvm-ffi==" not in arg for arg in cmd)


def test_bad_turbo_wheel_never_reaches_package_manager(managed, monkeypatch):
    root = managed / "turbo"
    write(root / "bin/python3")
    monkeypatch.setattr(rt.sys, "version_info", SimpleNamespace(major=3, minor=12))
    monkeypatch.setattr(rt, "_download_stream", lambda url, dst, **kw: dst.write_bytes(b"bad"))
    monkeypatch.setattr(rt.subprocess, "Popen", lambda *a, **kw: pytest.fail("unverified wheel"))
    with pytest.raises(RuntimeError, match="SHA-256"):
        rt._prepare_turbo_venv(root, {})
    assert not list(root.glob("*.whl"))
