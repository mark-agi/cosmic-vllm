from types import SimpleNamespace
import pytest
from cosmicvllm import runtimes as rt


FLAGS = ("--cuda-graph-max-bs", "--max-seq-len-override", "--max-running-requests",
         "--memory-ratio", "--num-tokens")


@pytest.fixture
def installed(tmp_path, monkeypatch):
    root = tmp_path / "turbo" / "ft-0.2.5-install"
    root.mkdir(parents=True)
    (root.parent / "current").symlink_to(root.name)
    exe = root / "bin/ft"
    exe.parent.mkdir()
    exe.write_text("fixture")
    sp = root / "lib/python3.12/site-packages"
    files = [sp / "freetoken/cli.py", sp / "freetoken/server/args.py",
             sp / "freetoken-0.2.5.dist-info/METADATA"]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Version: 0.2.5\n")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    calls = []
    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="--model-path " + " ".join(FLAGS), stderr="")
    monkeypatch.setattr(rt, "_runtime_root", lambda: tmp_path)
    monkeypatch.setattr(rt, "IS_WINDOWS", False)
    monkeypatch.setattr(rt, "IS_MACOS", False)
    monkeypatch.setattr(rt.subprocess, "run", run)
    rt._dedicated_help.cache_clear()
    return [str(root.parent / "current/bin/ft"), "serve"], [exe] + files, calls


def test_verified_single_user_switches_survive_process_restart(installed):
    cmd, files, calls = installed
    assert all(rt.supports_parallel_switch(cmd, flag) for flag in FLAGS)
    rt._dedicated_help.cache_clear()
    assert all(rt.supports_parallel_switch(cmd, flag) for flag in FLAGS)
    assert len(calls) == 1
    assert not rt.supports_parallel_switch(cmd, "--tensor-parallel-size")
    assert len(calls) == 2


@pytest.mark.parametrize("index", range(4))
def test_change_during_same_process_invalidates_probe(installed, monkeypatch, index):
    cmd, files, calls = installed
    assert rt.supports_parallel_switch(cmd, FLAGS[0])
    files[index].write_text("changed")
    monkeypatch.setattr(rt.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    assert not rt.supports_parallel_switch(cmd, FLAGS[0])


def test_external_or_unrecognized_launcher_never_reuses(installed, tmp_path):
    cmd, files, calls = installed
    for other in [[str(files[0]),"doctor"],[str(tmp_path/"ft"),"serve"]]:
        (tmp_path/"ft").touch()
        for _ in range(2):
            rt._dedicated_help.cache_clear()
            assert rt.supports_parallel_switch(other, FLAGS[0])
    assert len(calls) == 4


def test_failed_probe_does_not_poison_next_run(installed, monkeypatch):
    cmd, files, calls = installed
    with monkeypatch.context() as m:
        m.setattr(rt.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout=" ".join(FLAGS), stderr=""))
        assert not rt.supports_parallel_switch(cmd, FLAGS[0])
    rt._dedicated_help.cache_clear()
    assert rt.supports_parallel_switch(cmd, FLAGS[0])
    assert len(calls) == 1



def test_cache_write_is_optional_and_never_contains_help(installed, monkeypatch):
    cmd, files, calls = installed
    with monkeypatch.context() as m:
        def denied(*args, **kwargs):
            raise PermissionError("read only")
        m.setattr(rt.os, "replace", denied)
        assert rt.supports_parallel_switch(cmd, FLAGS[0])
    rt._dedicated_help.cache_clear()
    assert rt.supports_parallel_switch(cmd, FLAGS[1])
    assert len(calls) == 2
    stamp = files[0].parent.parent / ".single-user-probe-v1"
    assert len(bytes.fromhex(stamp.read_text())) == 32
    stamp.write_text("corrupt")
    rt._dedicated_help.cache_clear()
    assert rt.supports_parallel_switch(cmd, FLAGS[2])
    assert len(calls) == 3


def test_installer_seeds_current_probe(installed, monkeypatch):
    import shutil
    cmd, files, calls = installed
    monkeypatch.setattr(rt.platform, "machine", lambda: "x86_64")
    def prepare(build, hw):
        shutil.copytree(files[0].parent.parent, build, dirs_exist_ok=True)
        return str(build / "bin/ft")
    monkeypatch.setattr(rt, "_prepare_turbo_venv", prepare)
    exe = rt._install_cosmic_turbo_dedicated(files[0].parents[2], {})
    assert exe == cmd[0]
    assert all(rt.supports_parallel_switch(cmd, flag) for flag in FLAGS)
    assert len(calls) == 1


def test_environment_override_or_partial_help_not_persisted(installed, monkeypatch):
    cmd, files, calls = installed
    with monkeypatch.context() as m:
        m.setenv("PYTHONPATH", "/example")
        assert rt.supports_parallel_switch(cmd, FLAGS[0])
    rt._dedicated_help.cache_clear()
    with monkeypatch.context() as m:
        m.setattr(rt.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=FLAGS[0], stderr=""))
        assert rt.supports_parallel_switch(cmd, FLAGS[0])
        assert not rt.supports_parallel_switch(cmd, FLAGS[1])
    assert not (files[0].parent.parent / ".single-user-probe-v1").exists()
