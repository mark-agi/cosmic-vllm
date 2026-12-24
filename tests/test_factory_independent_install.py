"""Linux installation and dual-Volta failure recovery, offline / no real GPU."""
import hashlib
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import pytest
from cosmicvllm import runtimes as rt, supervisor
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters as ad

@pytest.fixture
def clean(tmp_path,monkeypatch):
    monkeypatch.setattr(rt, 'IS_MACOS', False)
    monkeypatch.setattr(rt, 'IS_WINDOWS', False)
    monkeypatch.setattr(rt, '_INSTALL_STATE', {})
    monkeypatch.setattr(rt, '_runtime_root', lambda: tmp_path)
    monkeypatch.setattr(rt, 'get_hardware_snapshot', lambda **kw:{})
    monkeypatch.setattr(rt, '_ensure_base_core_locked', lambda *a: pytest.fail("unwanted compatibility server"))
    monkeypatch.setenv('COSMICVLLM_EDITION', 'linux')
    cfg = CosmicConfig()
    monkeypatch.setattr(cfg, "resolved_binaries", lambda: {})
    for k in ("COSMIC_TURBO_BIN","COSMIC_COMPRESS_BIN"):
        monkeypatch.delenv(k, raising=False)
    return cfg

def wait(e):
    for i in range(200):
        cur=rt.get_install_states()[e]
        if cur["status"]!="installing":return cur
        time.sleep(.01)
    pytest.fail("worker still running")

def test_independent_universe_compress_and_turbo_installs(clean, monkeypatch):
    started = threading.Event()
    go = threading.Event()
    calls = []

    def install_compress(dest, hw, engine_id="cosmic_compress"):
        calls.append(dest.name)
        rt._update_state(engine_id, progress=53, message="同步进度")
        started.set()
        assert go.wait(3)

    monkeypatch.setattr(rt, "_install_cosmic_turbo_dedicated", lambda dest, hw: calls.append(dest.name))
    monkeypatch.setattr(rt, "_install_cosmic_compress_dedicated", install_compress)
    monkeypatch.setattr(rt, "_install_cosmic_universe_dedicated", lambda dest, hw, eid="cosmic_universe": calls.append(dest.name))

    assert rt.install_engine_async("cosmic_compress", clean)["ok"] and started.wait(2)
    try:
        dup_reply = rt.install_engine_async("cosmic_compress", clean)
        assert dup_reply["already_running"]
        assert dup_reply["state"]["engine_id"] == "cosmic_compress"
        assert dup_reply["state"]["progress"] == 53
        assert rt.install_engine_async("cosmic_turbo", clean)["ok"]
        assert wait("cosmic_turbo")["status"] == "completed"
        assert rt.install_engine_async("cosmic_universe", clean)["ok"]
        assert wait("cosmic_universe")["status"] == "completed"
        assert rt.get_install_states()["cosmic_compress"]["progress"] == 53
    finally:
        go.set()
    assert wait("cosmic_compress")["progress"] == 100
    assert sorted(calls) == ["compress", "turbo", "universe"] and "standard" not in rt.get_install_states()


def test_independent_error_and_retry(clean, monkeypatch):
    def broken(*args):
        raise RuntimeError("mock offline")

    monkeypatch.setattr(rt, "_install_cosmic_universe_dedicated", broken)
    assert rt.install_engine_async("cosmic_universe", clean)["ok"]
    assert wait("cosmic_universe")["status"] == "failed"
    monkeypatch.setattr(rt, "_install_cosmic_universe_dedicated", lambda *a: None)
    assert rt.install_engine_async("cosmic_universe", clean)["ok"]
    assert wait("cosmic_universe")["status"] == "completed"

def test_timeout_stops_installer_even_if_no_output():
    child=subprocess.Popen([sys.executable,"-c","import time;time.sleep(15)"],stdout=subprocess.PIPE,text=True)
    try:
        with pytest.raises(RuntimeError,match="超时"):
            rt._watch_turbo_dependencies(child,timeout_s=.2)
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=3)

def test_offline_pack_and_runtime_hash(clean, monkeypatch,tmp_path):
    src=Path(__file__).resolve().parents[1]
    out=tmp_path/'application'
    (out/'resources/scripts').mkdir(parents=True)
    backend=out/'resources/backend/cosmicvllm'
    backend.mkdir(parents=True)
    monkeypatch.setattr(rt,'__file__',str(backend/'runtimes.py'))
    p=subprocess.check_output(["node","-e","console.log(require('./desktop/build/stageTurbo.cjs').stageTurbo(process.argv[1]))",str(out)],cwd=src,text=True)
    wheel=Path(p.strip())
    assert hashlib.sha256(wheel.read_bytes()).hexdigest()==rt._FT_WHEELS[312][2]
    env=tmp_path/'turbo'
    (env/'bin').mkdir(parents=True)
    (env/'bin/python3').touch()
    (env/'bin/ft').touch()
    monkeypatch.setattr(rt.sys,'version_info',SimpleNamespace(major=3,minor=12))
    monkeypatch.setattr(rt,"_download_stream",lambda *a,**kw:pytest.fail('wheel unexpectedly fetched'))
    commands=[]
    def install(cmd,**kw):
        commands.append(cmd)
        assert Path(cmd[-1]).read_bytes()==wheel.read_bytes()
        return SimpleNamespace(stdout=["Downloading torch.whl","Installing collected packages"],wait=lambda **kw:0)
    monkeypatch.setattr(rt.subprocess,"Popen",install)
    assert rt._prepare_turbo_venv(env,{})==str(env/'bin/ft')
    assert len(commands)==1 and '--only-binary' in commands[0]
    assert rt.get_install_states()["cosmic_turbo"]["progress"]==87

@pytest.mark.parametrize("text,expect",[
    ("gguf_init_from_file: failed to open GGUF file 'Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00002-of-00002.gguf' (No such file or directory)","第 2/2 片"),
    ("unknown model architecture: test","不支持当前模型架构"),
    ("failed to load model","不足以判定"),
    ("failed to load model: invalid GGUF","模型权重格式"),
    ("error while loading shared libraries: libgpu.so: No such file or directory","运行依赖缺失"),
])
def test_evidence_instead_of_blame(text,expect):
    advice,_=supervisor.diagnose_load_failure([text,"failed to load model","server_run: exiting due to model loading error"])
    assert expect in advice and "切换原装" not in advice

def test_failed_launch_rejected_before_process(clean):
    for engine in ("standard","auto","cosmic_turbo","cosmic_compress","cosmic_universe"):
        with pytest.raises(ValueError,match="修复分片"):
            ad._launch_engine({"complete_shards":False},clean,"balanced",engine,{},{})

def test_dual_v100_guards_and_verified_wrapper(clean,tmp_path):
    item=dict(name="Qwen4-35B-A3B-GSQ-RCO-Q4_K_S",architecture="qwen4exp",is_moe=True,
              host_cards=[dict(name="Tesla V100-SXM2-16GB", index=i) for i in (0,1)],format="gguf")
    available={k:dict(available=True,formats=["gguf"]) for k in ("standard","cosmic_turbo","cosmic_compress","cosmic_universe")}
    bins=dict(strata="st",freetoken="ft",llamacpp="server")
    with pytest.raises(RuntimeError,match="Volta"):
        ad.pick_engine_for_model(item,"max_speed","auto",clean,bins,available)
    vf=tmp_path/"vf"
    vf.touch()
    bins["volta_vf"]=str(vf)
    assert ad.pick_engine_for_model(item,"max_speed","auto",clean,bins,available)=="cosmic_turbo"
    assert ad.pick_engine_for_model(item,"max_speed","standard",clean,bins,available)=="standard"

@pytest.mark.parametrize("edition",["linux","windows"])
def test_cuda_setup_never_bootstraps_a_compatibility_server(clean,edition):
    from cosmicvllm.plugins import execute_env_action
    result=execute_env_action("cuda_toolkit","install",clean,{},edition=edition)
    assert result["ok"] and result["open_url"]=="https://developer.nvidia.com/cuda-downloads"
    assert not rt.get_install_states()

def test_suite_respects_windows_linux_only_binary(clean,monkeypatch):
    monkeypatch.setattr(rt,"IS_WINDOWS",True)
    calls=[]
    monkeypatch.setattr(rt,"_install_cosmic_compress_dedicated",lambda dest,hw:calls.append(dest.name))
    res=rt.install_engine_async("cosmic_suite",clean)
    assert res["ok"] and list(res["results"])==["cosmic_compress"]
    assert wait("cosmic_compress")["status"]=="completed" and calls==["compress"]
