import pytest
from cosmicvllm import runtimes as rt
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters as engines


def test_controller_alone_is_not_an_installed_engine(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "_runtime_root", lambda: tmp_path)
    monkeypatch.setattr(rt, "IS_WINDOWS", False)
    root = tmp_path / "compress"
    ctl = root / "control/strata.py"
    ctl.parent.mkdir(parents=True)
    ctl.touch()
    assert not rt.dedicated_ready(str(ctl))
    for rel in ("control/python/bin/python3", f"components/engine/{rt._STRATA_RELEASE}/engine-component.json",
                f"components/engine/{rt._STRATA_RELEASE}/strata", ".verified"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    assert rt.dedicated_ready(str(ctl))
    (root / ".verified").unlink()
    assert not rt.dedicated_ready(str(ctl))


def test_unavailable_and_running_never_load(monkeypatch, tmp_path):
    monkeypatch.setenv("COSMICVLLM_EDITION", "linux")
    cfg = CosmicConfig()
    core = tmp_path / "llama-server"
    core.touch()
    bins = dict(kt=None, freetoken=None, llamacpp=str(core), strata=None, vllm_python=None)
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: bins)
    model = {"format":"gguf", "name":"qwen3.6-35b-a3b"}
    assert engines.pick_engine_for_model(model, "balanced", None, cfg) == "standard"
    for key in ("cosmic_compress","cosmic_universe","cosmic_turbo","vllm"):
        with pytest.raises(RuntimeError, match="未就绪"):
            engines.pick_engine_for_model(model, "balanced", key, cfg)
    monkeypatch.setattr(rt, "_INSTALL_STATE", {"standard":{"status":"installing"}})
    with pytest.raises(RuntimeError, match="仍在安装"):
        engines.pick_engine_for_model(model, "balanced", "standard", cfg)


def test_compress_bad_archive_never_replaces(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "IS_MACOS", False)
    monkeypatch.setattr(rt.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(rt, "_INSTALL_STATE", {})
    # Exercise the integrity path independently of the runner's free disk.
    from types import SimpleNamespace
    monkeypatch.setattr(rt.shutil, "disk_usage", lambda path: SimpleNamespace(free=6 * 1024**3))
    root = tmp_path / "compress"
    root.mkdir()
    sentinel = root / "keep"
    sentinel.write_text("ok")
    def broken(url, dst, **kwargs):
        dst.write_bytes(b"corrupt")
    monkeypatch.setattr(rt, "_download_stream", broken)
    with pytest.raises(RuntimeError, match="SHA-256"):
        rt._install_cosmic_compress_dedicated(root, {})
    assert sentinel.read_text()=="ok"
    assert list(tmp_path.iterdir()) == [root]
