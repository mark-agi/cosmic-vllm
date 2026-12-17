"""PCI vs compute inventory, physical card selection and multi-host placement."""
from unittest import mock
import pytest

from cosmicvllm import hardware as hw
from cosmicvllm import parallel
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines import adapters
from cosmicvllm.plugins import check_nvidia_driver, get_gpu_unlock_status

RTX = dict(index=0, name="NVIDIA GeForce RTX 4070", device_hex="2786", pci_bus_id="0000:04:00.0",
           gpu_uuid="GPU-a", driver_version="580.196.07", vram_free_mib=11264, vram_used_mib=1024, vram_total_mib=12288)
V100 = dict(index=1, name="Tesla V100 SXM2", device_hex="1DB1", pci_bus_id="0000:06:00.0",
            gpu_uuid="GPU-b", volta_revive_supported=True, vram_free_mib=15360, vram_used_mib=1024, vram_total_mib=16384)
RAY = {"--distributed-executor-backend", "--pipeline-parallel-size"}
SPLIT = {"--split-mode", "--tensor-split"}
HW = {"gpus":[RTX, V100]}
MODEL = {"format":"gguf", "path":"test.gguf", "size_gib":6.5, "name":"test", "host_cards":[RTX,V100],
         "host_vram_gib":28, "host_free_vram_gib":26, "explicit_gpu_ids":True}


def test_partial_inventory():
    pci = """0000:04:00.0 VGA compatible controller [0300]: NVIDIA Corporation Device [10de:2786]
0000:04:00.1 Audio device [0403]: NVIDIA Corporation Device [10de:22bb]
0000:06:00.0 3D controller [0302]: NVIDIA Corporation GV100GL [Tesla V100 SXM2 16GB] [10de:1db1] (rev a1)"""
    with mock.patch.object(hw.subprocess, "check_output", return_value=pci), mock.patch.object(hw.os, "name", "posix"):
        physical = hw.detect_bare_nvidia_gpus()
    merged = hw.reconcile_gpu_inventory([RTX],physical)
    assert len(merged)==2 and merged[0]["compute_available"]
    assert not merged[1]["compute_available"] and merged[1]["volta_revive_supported"]
    assert merged[1]["name"] == "NVIDIA Tesla V100 SXM2 16GB"
    assert hw._pci_slot("00000000:04:00.0")==RTX["pci_bus_id"]


def test_same_model_devices_keep_separate_slots():
    other = dict(RTX, index=1, gpu_uuid="GPU-c", pci_bus_id="0000:0a:00.0")
    result = hw.reconcile_gpu_inventory([other],[RTX,other])
    assert [g["pci_bus_id"] for g in result]==["0000:0a:00.0","0000:04:00.0"]
    assert [g["compute_available"] for g in result]==[True,False]
    assert len(hw.reconcile_gpu_inventory([RTX, other], [RTX, other]))==2


def test_windows_no_pci_location_matches_one_to_one():
    inv = [{"device_hex":"2786"}]*2
    assert len(hw.reconcile_gpu_inventory([RTX],inv))==2
    assert len(hw.reconcile_gpu_inventory([RTX,dict(RTX,index=1)],inv))==2


def test_mixed_volta_driver():
    h = {"has_volta_gpu":True,"gpus":[dict(RTX,gpu_unlock_supported=True)],"driver_version":"580",
         "bare_gpus":[RTX,V100],"unavailable_gpus":[V100]}
    with mock.patch("cosmicvllm.plugins.subprocess.check_output",return_value="driver : nvidia-driver-580-open - recommended"):
        d = check_nvidia_driver(h,edition="linux")
    assert d["recommended_package"]=="nvidia-driver-580" and d["upgrade_suggested"]
    assert "V100" in d["message"]
    assert not get_gpu_unlock_status(h,edition="linux")["hardware_supported"]


@pytest.mark.parametrize("ids", ["-1","0,0","1,,2","1a",",0","2","0,1,2","10000"])
def test_bad_pins(ids):
    with pytest.raises(ValueError):
        parallel.selected_hardware(HW,ids)


def test_vram_and_order(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES",raising=False)
    v=parallel.selected_hardware(HW,"1")
    assert v["total_vram_gib"]==16 and v["free_vram_gib"]==15
    assert not parallel.selected_hardware(HW,"0")["has_volta_gpu"]
    assert parallel.selected_hardware(HW,"1,0")["gpus"]==[V100,RTX]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","GPU-b")
    assert parallel.selected_hardware(HW,"")["gpus"]==[V100]
    with pytest.raises(ValueError):
        parallel.selected_hardware(HW,"0")


def test_weighted_layers():
    assert parallel.layer_args([V100,RTX],SPLIT,"",True)==["--split-mode","layer","--tensor-split","14592,10496"]
    assert not parallel.layer_args([RTX],SPLIT,"",True)
    assert not parallel.layer_args([V100,RTX],set(),"",False)
    with pytest.raises(ValueError):
        parallel.layer_args([V100,RTX],set(),"",True)
    with pytest.raises(ValueError):
        parallel.layer_args([dict(RTX,vram_free_mib=300),V100],SPLIT,"",True)
    with pytest.raises(ValueError):
        parallel.layer_args([RTX,V100],SPLIT,"--split-mode=none",True)


def test_engine_launch_split():
    cfg=CosmicConfig()
    with mock.patch.object(cfg, "resolved_binaries", return_value={"llamacpp":"llama-server"}), \
         mock.patch.object(adapters,"pick_engine_for_model",return_value="standard"), \
         mock.patch.object(adapters,"probe_llama_server_caps",return_value=SPLIT):
        spec=adapters.resolve_launch_spec(MODEL,cfg,18609,engine_override="standard")
    assert spec.command[-4:]==["--split-mode","layer","--tensor-split","10496,14592"]
    assert spec.resolved_options["split_weights"]=="10496,14592"


@pytest.mark.parametrize("bad", ["1.5",False,0,-1,65,None])
def test_degrees(bad):
    with pytest.raises(ValueError):
        parallel.positive_degree(bad,"TP")


def test_multi_machine_preflight():
    opts={"tensor_parallel_size":2,"pipeline_parallel_size":2}
    m=dict(MODEL,explicit_gpu_ids=False)
    env={"VLLM_HOST_IP":"192.168.1.20"}
    with mock.patch.object(parallel,"_ray_capacity",return_value={"nodes":[2,2],"free":4}):
        args,tp,pp = parallel.vllm_parallel("python",m,opts,RAY,env)
        assert tp*pp==4 and args==["--tensor-parallel-size","2","--pipeline-parallel-size","2","--distributed-executor-backend","ray"]
        assert env["RAY_ADDRESS"]=="auto"
    for cap in [{"nodes":[4,1],"free":5},{"nodes":[2,2],"free":3}]:
        with mock.patch.object(parallel,"_ray_capacity",return_value=cap),pytest.raises(ValueError):
            parallel.vllm_parallel("python",m,opts,RAY,env)
    for host in ["", "8.8.8.8","127.0.0.1","0.0.0.0"]:
        with pytest.raises(ValueError):
            parallel.vllm_parallel("python",m,opts,RAY,{"VLLM_HOST_IP":host})
    with pytest.raises(ValueError):
        parallel.vllm_parallel("python",MODEL,opts,RAY,env)
    with pytest.raises(ValueError):
        parallel.vllm_parallel("python",m,opts,set(),env)
    with pytest.raises(ValueError):
        parallel.vllm_parallel("python",m,{"tensor_parallel_size":3},RAY,env)


def test_cache_policy():
    m=dict(MODEL,host_gpu_name=RTX["name"],size_gib=1.04)
    def plan(engine,kv,ctx=4096):
        return adapters.plan_auto_offload(model=m,engine_id=engine,ctx=ctx,kv_request=kv,total_vram_gib=12,
                                          free_vram_gib=11,free_ram_gib=24,total_ram_gib=32,cpu_threads=12)
    assert plan("cosmic_turbo","auto")["kv_type"]=="f16"
    assert plan("cosmic_turbo","q8_0")["kv_type"]=="q8_0"
    assert plan("cosmic_compress","auto")["kv_type"]=="q4_0"
    assert plan("cosmic_turbo","auto",32768)["kv_type"]=="q4_0"


def test_turbo_tp_or_unsupported():
    cfg=CosmicConfig()
    twin=dict(MODEL,host_cards=[RTX,dict(RTX,index=1,gpu_uuid="GPU-c")])
    with mock.patch.object(cfg,"resolved_binaries",return_value={"freetoken":"ft"}), \
         mock.patch.object(adapters,"pick_engine_for_model",return_value="cosmic_turbo"), \
         mock.patch.object(adapters,"supports_parallel_switch",return_value=True) as capable:
        spec=adapters.resolve_launch_spec(twin,cfg,18167)
        assert spec.resolved_options["tensor_parallel_size"]==2
        assert spec.command[spec.command.index("--tensor-parallel-size")+1]=="2"
        capable.return_value=False
        with pytest.raises(ValueError):
            adapters.resolve_launch_spec(twin,cfg,18167)


def test_turbo_toolkit_fallback():
    cfg=CosmicConfig()
    with mock.patch.object(cfg,"resolved_binaries",return_value={"freetoken":"ft","llamacpp":"server"}), \
         mock.patch.object(adapters,"pick_engine_for_model",return_value="cosmic_turbo"), \
         mock.patch.object(adapters,"turbo_compiler_missing",return_value=True), \
         mock.patch.object(adapters,"gguf_core_ready",return_value=True), \
         mock.patch.object(adapters,"probe_llama_server_caps",return_value=SPLIT):
        spec=adapters.resolve_launch_spec(MODEL,cfg,18167)
        assert spec.internal_driver=="native_cuda_core"
        assert "GGUF" in spec.resolved_options["fallback_reason"]
        with pytest.raises(ValueError):
            adapters.resolve_launch_spec(dict(MODEL,format="safetensors"),cfg,18168)


def test_strata_gpu_selection():
    cfg=CosmicConfig()
    with mock.patch.object(cfg,"resolved_binaries",return_value={"strata":"strata"}), \
         mock.patch.object(adapters,"pick_engine_for_model",return_value="cosmic_compress"), \
         mock.patch.object(adapters,"supports_parallel_switch",return_value=True):
        model=dict(MODEL,name="Qwen3.6-35B-A3B-UD-Q4_K_XL",is_moe=True,size_gib=22.8)
        spec=adapters.resolve_launch_spec(model,cfg,18170, speculative=True)
        assert spec.command[spec.command.index("--gpu")+1]=="0,1"
        assert "--no-api-key" not in spec.command and "--custom-label" not in spec.command
        assert spec.command[spec.command.index("--drafting")+1]=="auto"


def test_windows_jit_toolkit(tmp_path,monkeypatch):
    from cosmicvllm import runtimes
    monkeypatch.setattr(runtimes,"IS_WINDOWS",True)
    monkeypatch.delenv("CUDA_HOME",raising=False)
    monkeypatch.delenv("CUDA_PATH",raising=False)
    (tmp_path/"Lib/site-packages/tvm_ffi").mkdir(parents=True)
    ft=str(tmp_path/"Scripts/ft.exe")
    with mock.patch.object(runtimes.shutil,"which",return_value=None):
        assert runtimes.turbo_compiler_missing(ft)
        monkeypatch.setenv("CUDA_PATH",str(tmp_path))
        (tmp_path/"bin").mkdir()
        (tmp_path/"bin/nvcc.exe").touch()
        assert not runtimes.turbo_compiler_missing(ft)
