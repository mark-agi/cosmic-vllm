"""All network, GPU and process operations are fakes. No system installer is run."""

import hashlib
import io
import os
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cosmicvllm import volta_install as vf


def _tar(extra=None, version=b"0.1.7 184a917\n"):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for name, content, mode in [
            ("bin", None, 0o755), ("bin/vf", b"test", 0o4755), ("VERSION", version, 0o644)
        ]:
            item = tarfile.TarInfo(f"{vf._PACKAGE}/{name}")
            item.mode = mode
            if content is None:
                item.type = tarfile.DIRTYPE
                tar.addfile(item)
            else:
                item.size = len(content)
                tar.addfile(item, io.BytesIO(content))
        alias = tarfile.TarInfo(f"{vf._PACKAGE}/bin/volta-forever")
        alias.type, alias.linkname = tarfile.SYMTYPE, "vf"
        tar.addfile(alias)
        if extra is not None:
            tar.addfile(extra)
    return data.getvalue()


@pytest.fixture
def offline(tmp_path, monkeypatch):
    data = _tar()
    opener = Mock()
    opener.open.return_value = io.BytesIO(data)
    monkeypatch.setattr(vf.urllib.request, "build_opener", lambda handler: opener)
    monkeypatch.setattr(vf, "_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(vf, "_SIZE", len(data))
    monkeypatch.setattr(vf.platform, "system", lambda: "Linux")
    monkeypatch.setattr(vf.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(vf.platform, "libc_ver", lambda: ("glibc", "2.34"))
    monkeypatch.setattr(vf.shutil, "which", lambda *args, **kwargs: "/usr/bin/tool")
    monkeypatch.setattr(vf.shutil, "disk_usage", lambda path: SimpleNamespace(free=5 * 1024**3))
    uid = tmp_path.stat().st_uid or 1001
    monkeypatch.setattr(vf.os, "geteuid", lambda: uid, raising=False)
    monkeypatch.setattr(vf.os, "getuid", lambda: uid, raising=False)
    if tmp_path.stat().st_uid == 0:
        # Some CI environments run as root. Keep a synthetic ordinary user's ownership.
        orig = Path.lstat
        monkeypatch.setattr(Path, "lstat", lambda path: (
            SimpleNamespace(st_uid=uid, st_mode=orig(path).st_mode) if path == tmp_path else orig(path)))
    events = []

    def run(package, command, timeout):
        assert package.parent.stat().st_mode & 0o077 == 0
        assert not (tmp_path / "volta").exists()
        events.append(command)
        if command == "fetch":
            lib = package / "cuda-12.9.2/lib"
            lib.mkdir(parents=True)
            for name in ("libcublas.so.12", "libcublasLt.so.12", "libnvJitLink.so.12"):
                (lib / name).write_bytes(b"runtime")

    monkeypatch.setattr(vf, "_run", run)
    monkeypatch.setattr(vf, "_publish", lambda package, target: package.rename(target))
    return events, opener


def test_private_install_and_two_checks(tmp_path, offline):
    events, opener = offline
    vf.install_volta(tmp_path, lambda p, msg: events.append(p), lambda: events.append("check"))
    assert events == ["check", 5, 25, 35, "fetch", 90, "doctor", 98, "check"]
    opener.open.assert_called_once_with(vf._URL, timeout=30)
    target = tmp_path / "volta"
    assert list(tmp_path.iterdir()) == [target]
    assert (target / "bin/vf").stat().st_mode & 0o7777 == 0o700
    assert (target / "bin/volta-forever").resolve() == target / "bin/vf"


@pytest.mark.parametrize("stage", ["first", "second", "fetch", "doctor", "download"])
def test_aborts_cleanly_without_secrets(tmp_path, offline, monkeypatch, stage):
    events, opener = offline
    error = RuntimeError("url?token=private")
    checks = Mock(side_effect=[error] if stage == "first" else [None, error if stage == "second" else None])
    if stage == "download":
        opener.open.side_effect = error
    run = vf._run

    def fail(package, command, timeout):
        if command == stage:
            raise error
        run(package, command, timeout)

    monkeypatch.setattr(vf, "_run", fail)
    with pytest.raises(ValueError) as exc:
        vf.install_volta(tmp_path, Mock(), checks)
    assert "private" not in str(exc.value)
    assert checks.call_count == (2 if stage == "second" else 1)
    assert not list(tmp_path.iterdir())
    if stage == "first":
        opener.open.assert_not_called()


@pytest.mark.parametrize("kind", ["root", "arch", "platform", "libc", "space", "link", "dir", "tool"])
def test_preflight_fails_before_network(tmp_path, offline, monkeypatch, kind):
    _, opener = offline
    if kind == "root":
        monkeypatch.setattr(os, "geteuid", lambda: 0)
    elif kind == "arch":
        monkeypatch.setattr(vf.platform, "machine", lambda: "aarch64")
    elif kind == "platform":
        monkeypatch.setattr(vf.platform, "system", lambda: "Darwin")
    elif kind == "libc":
        monkeypatch.setattr(vf.platform, "libc_ver", lambda: ("glibc", "2.33"))
    elif kind == "space":
        monkeypatch.setattr(vf.shutil, "disk_usage", lambda path: SimpleNamespace(free=200))
    elif kind == "tool":
        monkeypatch.setattr(vf.shutil, "which", lambda *args, **kwargs: None)
    elif kind == "link":
        (tmp_path / "volta").symlink_to("missing")
    else:
        (tmp_path / "volta").mkdir()
    prior = list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        vf.install_volta(tmp_path, Mock(), Mock())
    opener.open.assert_not_called()
    assert list(tmp_path.iterdir()) == prior


def test_hash_before_any_execution(tmp_path, offline, monkeypatch):
    monkeypatch.setattr(vf, "_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="完整性"):
        vf.install_volta(tmp_path, Mock(), Mock())
    assert not offline[0] and not list(tmp_path.iterdir())


@pytest.mark.parametrize("url", ["http://github.com/evil", "file:///tmp/a", "https://github.com.example/x"])
def test_reject_redirect_before_following(url):
    with pytest.raises(ValueError, match="地址"):
        vf._ReleaseRedirect().redirect_request(None, None, 302, "", {}, url)


@pytest.mark.parametrize("name,kind", [
    ("../other", tarfile.REGTYPE), ("/absolute", tarfile.REGTYPE),
    ("bad", tarfile.SYMTYPE), ("bad", tarfile.LNKTYPE), ("bad", tarfile.FIFOTYPE),
])
def test_unsafe_archive(tmp_path, name, kind):
    item = tarfile.TarInfo(name if name.startswith("/") else f"{vf._PACKAGE}/{name}")
    item.type, item.linkname = kind, "../other"
    archive = tmp_path / "test.tar.gz"
    archive.write_bytes(_tar(item))
    with pytest.raises(ValueError):
        vf._unpack(archive, tmp_path / "stage")
    assert not (tmp_path / "other").exists()


def test_reject_wrong_version(tmp_path):
    archive = tmp_path / "test.tar.gz"
    archive.write_bytes(_tar(version=b"0.1.6"))
    with pytest.raises(ValueError, match="版本"):
        vf._unpack(archive, tmp_path / "stage")


def test_empty_fetch_result_does_not_activate(tmp_path, offline, monkeypatch):
    monkeypatch.setattr(vf, "_run", Mock())
    with pytest.raises(ValueError, match="不完整"):
        vf.install_volta(tmp_path, Mock(), Mock())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("command,reason", [("fetch", "校验失败"), ("doctor", "自检未通过")])
def test_reject_failed_command_without_exposing_logs(tmp_path, command, reason, monkeypatch):
    proc = Mock()
    proc.wait.return_value = 1
    popen = Mock(return_value=proc)
    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(ValueError, match=reason):
        vf._run(tmp_path, command, 60)
    assert popen.call_args.args[0] == [str(tmp_path / "bin/vf"), command]
    assert popen.call_args.kwargs["stdout"] == popen.call_args.kwargs["stderr"] == subprocess.DEVNULL


@pytest.mark.parametrize("command", ["fetch", "doctor"])
def test_kill_process_group_on_timeout(tmp_path, command, monkeypatch):
    proc = Mock(pid=321)
    proc.wait.side_effect = [subprocess.TimeoutExpired(command, 1), -9]
    popen = Mock(return_value=proc)
    kill = Mock()
    monkeypatch.setenv("VF_CUDA12", "other")
    monkeypatch.setenv("LD_PRELOAD", "other")
    monkeypatch.setenv("SECRET", "other")
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(os, "killpg", kill, raising=False)
    monkeypatch.setattr(vf.signal, "SIGKILL", 9, raising=False)
    with pytest.raises(ValueError, match="超时"):
        vf._run(tmp_path, command, 1)
    params = popen.call_args.kwargs
    assert params["start_new_session"]
    assert not {"VF_CUDA12", "LD_PRELOAD", "SECRET"}.intersection(params["env"])
    kill.assert_called_once_with(321, 9)
    assert proc.wait.call_count == 2


def test_concurrent_target_never_replaced(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "volta"
    source.mkdir()
    target.mkdir()
    rename = Mock(return_value=-1)
    monkeypatch.setattr(vf.ctypes, "CDLL", Mock(return_value=SimpleNamespace(renameat2=rename)))
    monkeypatch.setattr(vf.ctypes, "get_errno", lambda: vf.errno.EEXIST)
    with pytest.raises(ValueError, match="已存在"):
        vf._publish(source, target)
    rename.assert_called_once_with(-100, os.fsencode(source), -100, os.fsencode(target), 1)
