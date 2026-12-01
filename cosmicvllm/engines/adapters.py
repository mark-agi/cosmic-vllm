from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import CosmicConfig, has_multi_turboquant
from ..runtimes import get_install_states, probe_llama_server_caps

# Customer-facing modes/engines (internal runtime names are NEVER exposed externally)
ENGINE_ORDER_WIN = ["cosmic_turbo", "cosmic_compress", "vllm", "standard"]
ENGINE_ORDER_LINUX = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm", "standard"]
ENGINE_ORDER = ENGINE_ORDER_LINUX if platform.system().lower() == "linux" else ENGINE_ORDER_WIN

PUBLIC_ENGINE_ALIAS: dict[str, str] = {
    "cosmic_turbo": "cosmic_turbo",
    "freetoken": "cosmic_turbo",
    "cosmic_compress": "cosmic_compress",
    "strata": "cosmic_compress",
    "cosmic_universe": "cosmic_universe",
    "ktransformers": "cosmic_universe",
    "kt": "cosmic_universe",
    "vllm": "vllm",
    "standard": "standard",
    "llamacpp": "standard",
}

PUBLIC_ENGINE_LABELS: dict[str, str] = {
    "cosmic_turbo": "Cosmic 极速狂飙模式",
    "cosmic_compress": "Cosmic 超级压缩模式",
    "cosmic_universe": "压缩宇宙模式",
    "vllm": "vLLM 官方",
    "standard": "普通模式",
}


def resolve_edition(edition: str | None = None) -> str:
    if edition and edition.lower() in ("windows", "linux"):
        return edition.lower()
    return "linux" if platform.system().lower() == "linux" else "windows"


def get_performance_modes(edition: str | None = None) -> list[dict[str, Any]]:
    ed = resolve_edition(edition)
    modes: list[dict[str, Any]] = [
        {
            "id": "max_speed",
            "name": "Cosmic 极速狂飙",
            "en_name": "Cosmic Turbo",
            "target_tps": "80 – 200+ tok/s",
            "tagline": "极致出字速度 · 统一动态 LRU 显存专家缓存 + 批处理极致调优",
            "preferred_engines": ["cosmic_turbo", "cosmic_compress", "standard", "vllm"],
            "defaults": {"context_length": 16384, "kv_cache": "q8_0", "speculative": True},
        },
        {
            "id": "balanced",
            "name": "Cosmic 超级压缩",
            "en_name": "Cosmic Compress",
            "target_tps": "25 – 115+ tok/s",
            "tagline": "显存 + 大内存多级压榨 + 块级投机加速，有限显存结合大内存高速稳定运行百亿级超大模型",
            "preferred_engines": ["cosmic_compress", "cosmic_turbo", "vllm", "standard"],
            "defaults": {"context_length": 32768, "kv_cache": "q4_0", "speculative": True},
        },
        {
            "id": "memory_tier",
            "name": "压缩宇宙越级" if ed == "linux" else "超大内存越级",
            "en_name": "Cosmic Universe" if ed == "linux" else "Memory Tier",
            "target_tps": "10 – 40+ tok/s" if ed == "linux" else "5 – 35+ tok/s",
            "tagline": (
                "Linux 专属 512G–1TB 压缩宇宙核心 + NUMA 多线程亲和，单卡冲刺满血 671B Q4/Q8"
                if ed == "linux"
                else "128G / 256G / 512G 联合池冲击 125B–671B 最大参数天花板"
            ),
            "preferred_engines": (
                ["cosmic_universe", "cosmic_compress", "cosmic_turbo", "standard"]
                if ed == "linux"
                else ["cosmic_compress", "cosmic_turbo", "standard"]
            ),
            "defaults": {"context_length": 16384, "kv_cache": "q4_0", "speculative": True},
        },
    ]
    return modes


PERFORMANCE_MODES: list[dict[str, Any]] = get_performance_modes()


def to_public_engine_id(raw_id: str | None) -> str | None:
    if not raw_id:
        return None
    return PUBLIC_ENGINE_ALIAS.get(raw_id.lower(), raw_id)


def engine_display_name(raw_id: str | None) -> str:
    pub = to_public_engine_id(raw_id) or ""
    return PUBLIC_ENGINE_LABELS.get(pub, pub or "未加载")


@dataclass
class EngineLaunchSpec:
    engine_id: str  # cosmic_turbo | cosmic_compress | cosmic_universe | vllm | standard
    internal_driver: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    port: int = 18080
    base_url: str = "http://127.0.0.1:18080"
    stop_command: list[str] | None = None
    supports_anthropic_native: bool = False
    resolved_options: dict[str, Any] = field(default_factory=dict)


def detect_all_engines(cfg: CosmicConfig, edition: str | None = None) -> list[dict[str, Any]]:
    ed = resolve_edition(edition)
    bins = cfg.resolved_binaries()
    ft_bin = bins["freetoken"]
    st_bin = bins["strata"]
    kt_bin = bins["kt"]
    vl_py = bins["vllm_python"]
    lc_bin = bins["llamacpp"]

    has_cuda_gguf = bool(lc_bin and os.path.isfile(lc_bin))
    vllm_ok = bool(vl_py and os.path.isfile(vl_py))
    tq_ok = has_multi_turboquant(vl_py)
    install_states = get_install_states()

    def _gguf_meta(dedicated_bin: str | None, dedicated_label: str) -> tuple[bool, str, str]:
        if dedicated_bin and os.path.isfile(dedicated_bin):
            return True, "dedicated", f"专用核心就绪 ({dedicated_label})"
        if has_cuda_gguf:
            return True, "native_builtin", "内置 CUDA 核心就绪"
        return False, "not_installed", "未安装核心 · 可一键部署"

    turbo_ok, turbo_tier, turbo_status = _gguf_meta(ft_bin, "Turbo Core")
    comp_ok, comp_tier, comp_status = _gguf_meta(st_bin, "Compress Core")
    uni_ok, uni_tier, uni_status = _gguf_meta(kt_bin, "Linux Universe")
    std_ok = has_cuda_gguf
    std_tier = "native_builtin" if has_cuda_gguf else "not_installed"
    std_status = "内置 CUDA 核心就绪" if has_cuda_gguf else "未安装核心 · 可一键部署"

    engines: list[dict[str, Any]] = [
        {
            "id": "cosmic_turbo",
            "name": "Cosmic 极速狂飙",
            "role": "全能高速与 MoE 热缓存引擎",
            "description": "大吞吐 Batch 优化 + 动态 LRU 显存专家热缓存与 FlashAttention-2，面向稠密与 MoE 模型释放极致出字速度。",
            "available": turbo_ok,
            "bundled": has_cuda_gguf or bool(ft_bin),
            "runtime_tier": turbo_tier,
            "status_label": turbo_status,
            "installable": not turbo_ok,
            "install_state": install_states.get("cosmic_turbo"),
            "binary": "Cosmic Runtime · Turbo Core" if turbo_ok else None,
            "version": "v2.1 · Turbo" if ft_bin else ("v2.1 · CUDA 加速就绪" if has_cuda_gguf else "待安装"),
            "formats": ["gguf", "safetensors"] if ft_bin else ["gguf"],
            "supports_anthropic": bool(ft_bin),
            "supports_moe_offload": True,
            "supports_speculative": True,
            "min_driver": "535+ (CUDA 12/13)",
            "platforms": ["Windows 独立版", "Linux 独立版"],
            "edition_scope": "both",
        },
        {
            "id": "cosmic_compress",
            "name": "Cosmic 超级压缩",
            "role": "显存 + 内存分级压榨核心",
            "description": "自动开启 Q4 KV Cache 显存压缩 + 智能分层与 MoE 专家缓存卸载，让有限显存结合大内存跑起更大参数与长上下文。",
            "available": comp_ok,
            "bundled": has_cuda_gguf or bool(st_bin),
            "runtime_tier": comp_tier,
            "status_label": comp_status,
            "installable": not comp_ok,
            "install_state": install_states.get("cosmic_compress"),
            "binary": "Cosmic Runtime · Compress Core" if comp_ok else None,
            "version": "v2.1 · Compress" if st_bin else ("v2.1 · 分级压缩就绪" if has_cuda_gguf else "待安装"),
            "formats": ["gguf"],
            "supports_anthropic": bool(st_bin),
            "supports_moe_offload": True,
            "supports_speculative": True,
            "min_driver": "535+ (CUDA 12/13)",
            "platforms": ["Windows 独立版", "Linux 独立版"],
            "edition_scope": "both",
        },
    ]

    engines.append({
        "id": "cosmic_universe",
        "name": "压缩宇宙",
        "role": "Linux 专属 · 大内存超巨模型核心",
        "description": (
            "面向 64GB–1TB+ 大内存 Linux 节点的专属加速核心，全物理核批处理与 NUMA/MoE 混合调度，轻松越级跑百亿至 671B 超大模型。"
            if ed == "linux"
            else "Linux 原生大内存内核专属（支持 64GB–1TB+ 越级跑 671B 超大模型）。Windows 节点可通过公网穿透直接联动你的 Linux 算力机，或一键下载 CosmicVLLM Linux 版。"
        ),
        "available": uni_ok if ed == "linux" else False,
        "available_on_edition": ed == "linux",
        "bundled": (has_cuda_gguf or bool(kt_bin)) if ed == "linux" else False,
        "installed_local": uni_ok if ed == "linux" else False,
        "runtime_tier": uni_tier if ed == "linux" else "linux_exclusive",
        "status_label": uni_status if ed == "linux" else "Linux 专属内核",
        "installable": (not bool(kt_bin)) if ed == "linux" else False,
        "install_state": install_states.get("cosmic_universe") if ed == "linux" else None,
        "binary": ("Cosmic Universe (Linux Native)" if uni_ok else None) if ed == "linux" else None,
        "version": (
            ("v2.4 · 专用内核" if kt_bin else ("v2.4 · Linux 分层内核就绪" if has_cuda_gguf else "待安装"))
            if ed == "linux"
            else "Linux 版专属"
        ),
        "formats": ["gguf", "safetensors"] if (ed == "linux" and kt_bin) else ["gguf"],
        "supports_anthropic": False,
        "supports_moe_offload": True,
        "supports_speculative": True,
        "linux_exclusive": True,
        "min_driver": "535+ (Linux 原生内核)",
        "platforms": ["Linux 独立版专属"],
        "edition_scope": "linux",
    })

    engines.extend([
        {
            "id": "vllm",
            "name": "vLLM 官方",
            "role": "企业高并发 Safetensors 引擎",
            "description": "工业级 PagedAttention 连续批处理，面向多用户高并发 API 吞吐与原始 Safetensors HuggingFace 目录权重。",
            "available": vllm_ok,
            "bundled": False,
            "runtime_tier": "dedicated" if vllm_ok else "not_installed",
            "status_label": "vLLM 已就绪" if vllm_ok else "需部署组件 (仅 Safetensors)",
            "installable": not vllm_ok,
            "install_state": install_states.get("vllm"),
            "binary": "vLLM Official Runtime" if vllm_ok else None,
            "version": "vLLM + KV Compress" if (vllm_ok and tq_ok) else ("vLLM 已就绪" if vllm_ok else "未安装"),
            "formats": ["safetensors"],
            "supports_anthropic": False,
            "supports_moe_offload": False,
            "supports_speculative": True,
            "turboquant_ready": tq_ok,
            "min_driver": "535+ (CUDA 12/13)",
            "platforms": ["Windows 独立版", "Linux 独立版"],
            "edition_scope": "both",
        },
        {
            "id": "standard",
            "name": "普通模式",
            "role": "全格式 GGUF 通用稳态核心",
            "description": "轻量原生 C++/CUDA 核心，广泛兼容各类 GGUF 稠密与稀疏模型，开箱即用、显存余量稳定。",
            "available": std_ok,
            "bundled": std_ok,
            "runtime_tier": std_tier,
            "status_label": std_status,
            "installable": not std_ok,
            "install_state": install_states.get("standard"),
            "binary": "Cosmic Standard GGUF Core" if std_ok else None,
            "version": "v2.1 · CUDA 标准版" if std_ok else "待安装",
            "formats": ["gguf"],
            "supports_anthropic": False,
            "supports_moe_offload": True,
            "supports_speculative": False,
            "min_driver": "535+ (CUDA 12+)",
            "platforms": ["Windows 独立版", "Linux 独立版"],
            "edition_scope": "both",
        },
    ])
    return engines


def pick_engine_for_model(model: dict[str, Any], mode: str, requested_engine: str | None, cfg: CosmicConfig) -> str:
    bins = cfg.resolved_binaries()
    has_gguf_core = bool(bins["llamacpp"] and os.path.isfile(bins["llamacpp"]))
    avail = {
        "cosmic_turbo": bool(bins["freetoken"]) or has_gguf_core,
        "cosmic_compress": bool(bins["strata"]) or has_gguf_core,
        "cosmic_universe": (bool(bins["kt"]) or has_gguf_core) and platform.system().lower() == "linux",
        "vllm": bool(bins["vllm_python"]),
        "standard": has_gguf_core,
    }
    fmt = model.get("format", "gguf")
    norm_req = to_public_engine_id(requested_engine) if requested_engine and requested_engine != "auto" else None
    if norm_req and avail.get(norm_req):
        if fmt == "safetensors" and norm_req in ("cosmic_compress", "standard"):
            if avail["vllm"]:
                return "vllm"
        else:
            return norm_req

    low = (model.get("name", "") + " " + model.get("path", "")).lower()
    is_moe = bool(model.get("is_moe"))
    size_gib = float(model.get("size_gib") or 0.0)

    if fmt == "safetensors":
        if avail["vllm"]:
            return "vllm"
        if bins["freetoken"]:
            return "cosmic_turbo"
        raise RuntimeError("未安装支持 Safetensors 目录格式的运行核心（请先在「硬件」页一键部署 vLLM 官方组件，或下载 GGUF 模型直接运行）")

    is_compress_flagship = "flash-next" in low or "deepseek-v4.1" in low or "deepseekv4.1" in low
    is_qwen36_moe = "qwen3.6-35b" in low or "35b-a3b" in low
    is_gemma_e = "gemma-4-e2b" in low or "gemma-4-e4b" in low

    if is_gemma_e and avail["standard"]:
        return "standard"

    if size_gib >= 200 and avail.get("cosmic_universe"):
        return "cosmic_universe"

    if is_compress_flagship and avail["cosmic_compress"]:
        return "cosmic_compress"

    if mode == "max_speed":
        if is_moe and avail["cosmic_turbo"]:
            return "cosmic_turbo"
        if avail["standard"]:
            return "standard"
    elif mode == "memory_tier":
        if avail.get("cosmic_universe"):
            return "cosmic_universe"
        if avail["cosmic_compress"]:
            return "cosmic_compress"
        if avail["standard"]:
            return "standard"
    else:
        if is_qwen36_moe and avail["cosmic_turbo"]:
            return "cosmic_turbo"
        if is_moe and avail["cosmic_turbo"]:
            return "cosmic_turbo"
        if avail["standard"]:
            return "standard"

    for eid in ENGINE_ORDER:
        if avail.get(eid):
            return eid
    raise RuntimeError("本机未检测到可用推理运行核心，请前往「硬件」页一键部署标准核心。")


def _build_native_llama_cmd(
    lc_bin: str,
    model: dict[str, Any],
    engine_id: str,
    port: int,
    ctx: int,
    kv: str,
    caps: set[str],
    total_vram_gib: float = 0.0,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if os.name == "nt":
        lc_dir = os.path.dirname(os.path.abspath(lc_bin))
        cur_path = env.get("PATH", "")
        if lc_dir and lc_dir.lower() not in cur_path.lower():
            env["PATH"] = f"{lc_dir};{cur_path}" if cur_path else lc_dir
    else:
        lc_dir = os.path.dirname(lc_bin)
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        if lc_dir and lc_dir not in cur_ld.split(":"):
            env["LD_LIBRARY_PATH"] = f"{lc_dir}:{cur_ld}" if cur_ld else lc_dir

    llama_kv = "q4_0" if kv in ("iso3", "q4_0", "turbo2", "turboquant_iso3") else (
        "q8_0" if kv in ("iso4", "q8_0", "int8", "turboquant_iso4") else "f16"
    )
    if engine_id == "cosmic_compress":
        llama_kv = "q4_0"

    is_moe = bool(model.get("is_moe"))
    size_gib = float(model.get("size_gib") or 0.0)
    cmd = [
        lc_bin,
        "-m", model["path"],
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", str(ctx),
    ]
    if "--alias" in caps and model.get("name"):
        cmd += ["--alias", str(model["name"])]
    if "-fa" in caps:
        cmd += ["-fa", "on"]
    if "-ctk" in caps and "-ctv" in caps:
        cmd += ["-ctk", llama_kv, "-ctv", llama_kv]
    if "--metrics" in caps:
        cmd += ["--metrics"]

    profile_name = "standard"
    if engine_id == "cosmic_turbo":
        profile_name = "turbo_cuda"
        if "-b" in caps and "-ub" in caps:
            cmd += ["-b", "4096", "-ub", "1024"]
        if "--fit" in caps and "--fit-target" in caps:
            cmd += ["--fit", "on", "--fit-target", "512"]
        if is_moe and "--moe-cache-mib" in caps and total_vram_gib >= 12:
            cache_mib = max(2048, int((total_vram_gib - 3.0) * 1024))
            cmd += ["--moe-cache-mib", str(cache_mib)]
    elif engine_id == "cosmic_compress":
        profile_name = "compress_tiered"
        if "--fit" in caps and "--fit-target" in caps:
            cmd += ["--fit", "on", "--fit-target", "1536"]
        if is_moe and size_gib > max(total_vram_gib * 0.85, 1.0):
            if "--cpu-moe" in caps:
                cmd += ["--cpu-moe"]
            if "--moe-cache-mib" in caps and total_vram_gib >= 8:
                cache_mib = max(1536, int((total_vram_gib - 3.5) * 1024))
                cmd += ["--moe-cache-mib", str(cache_mib)]
    elif engine_id == "cosmic_universe":
        profile_name = "linux_universe_offload"
        phys_t = max(4, (os.cpu_count() or 8) // 2)
        if "-t" in caps and "-tb" in caps:
            cmd += ["-t", str(phys_t), "-tb", str(max(phys_t, (os.cpu_count() or phys_t)))]
        if "--fit" in caps and "--fit-target" in caps:
            cmd += ["--fit", "on", "--fit-target", "1024"]
        if is_moe and size_gib > max(total_vram_gib * 0.9, 1.0) and "--cpu-moe" in caps:
            cmd += ["--cpu-moe"]
    else:
        if "--fit" in caps and "--fit-target" in caps:
            cmd += ["--fit", "on", "--fit-target", "1024"]

    return cmd, env, {"profile": profile_name, "context_length": ctx, "kv_cache": llama_kv}


def resolve_launch_spec(
    model: dict[str, Any],
    cfg: CosmicConfig,
    port: int,
    mode: str = "balanced",
    engine_override: str | None = None,
    context_length: int | None = None,
    kv_cache: str | None = None,
    speculative: bool | None = None,
) -> EngineLaunchSpec:
    engine_id = pick_engine_for_model(model, mode, engine_override, cfg)
    bins = cfg.resolved_binaries()
    ctx = int(context_length or cfg.context_length or 16384)
    kv = (kv_cache or cfg.turboquant_preset or "q8_0").lower()
    use_spec = cfg.speculative_enabled if speculative is None else bool(speculative)

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    model_path = model["path"]
    low = (model.get("name", "") + " " + model_path).lower()

    if engine_id == "cosmic_universe" and bins["kt"]:
        kt_bin = bins["kt"]
        gguf_dir = os.path.dirname(model_path) if os.path.isfile(model_path) else model_path
        cmd = [
            kt_bin,
            "--model_path", gguf_dir,
            "--gguf_path", gguf_dir,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--max_new_tokens", "4096",
            "--cache_lens", str(min(ctx, 32768)),
            "--use_cuda_graph", "true",
        ]
        return EngineLaunchSpec(
            engine_id="cosmic_universe",
            internal_driver="universe_core",
            command=cmd,
            env=env,
            port=port,
            base_url=f"http://127.0.0.1:{port}",
            supports_anthropic_native=False,
            resolved_options={"mode": mode, "context_length": min(ctx, 32768), "numa_amx": True},
        )

    if engine_id == "cosmic_turbo" and bins["freetoken"]:
        ft_bin = bins["freetoken"]
        cmd = [
            ft_bin, "serve",
            "--model-path", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--enable-timings-report",
        ]
        if model.get("is_moe"):
            cmd += ["--moe-strategy", "auto", "--moe-cache-auto", "--kv-reserve-tokens", str(min(ctx, 32768))]
            if mode == "memory_tier":
                cmd += ["--embed-weights", "host"]
        if use_spec and model.get("has_mtp"):
            cmd += ["--spec-algo", "mtp"]
        return EngineLaunchSpec(
            engine_id="cosmic_turbo",
            internal_driver="turbo_core",
            command=cmd,
            env=env,
            port=port,
            base_url=f"http://127.0.0.1:{port}",
            supports_anthropic_native=True,
            resolved_options={"mode": mode, "context_length": ctx, "speculative": use_spec and bool(model.get("has_mtp"))},
        )

    if engine_id == "cosmic_compress" and bins["strata"]:
        st_bin = bins["strata"]
        is_q36 = "qwen3.6-35b" in low or "35b-a3b" in low
        is_fn = "flash-next" in low
        is_dsv41 = "deepseek-v4.1" in low or "deepseekv4.1" in low
        if is_q36 or is_fn or is_dsv41:
            if is_q36:
                family = "qwen36"
                m_arg = "ud-q4_k_xl" if "q4_k_xl" in low else "ud-q6_k_xl"
            elif is_dsv41:
                family = "dsv41"
                m_arg = "q2_0"
            else:
                family = "qwen"
                if "iq3_s" in low:
                    m_arg = "iq3_s"
                elif "iq2_xs" in low:
                    m_arg = "iq2_xs"
                else:
                    m_arg = "q2_0"

            # Resolve Strata control Python launcher directly when available (avoids cmd.exe shim quoting issues)
            st_path = Path(st_bin)
            st_prefix: list[str]
            st_env = env.copy()
            if st_path.name.lower() == "strata.py":
                bundled_py = st_path.parent / "python" / ("python.exe" if os.name == "nt" else "python3")
                if bundled_py.is_file():
                    st_prefix = [str(bundled_py), str(st_path)]
                    st_env["PYTHONNOUSERSITE"] = "1"
                    st_env.pop("PYTHONHOME", None)
                    st_env.pop("PYTHONPATH", None)
                else:
                    st_prefix = [sys.executable, str(st_path)]
            elif st_path.name.lower() == "strata.cmd" and (st_path.parent.parent / "strata.py").is_file():
                ctrl_dir = st_path.parent.parent
                bundled_py = ctrl_dir / "python" / "python.exe"
                if bundled_py.is_file():
                    st_prefix = [str(bundled_py), str(ctrl_dir / "strata.py")]
                    st_env["PYTHONNOUSERSITE"] = "1"
                    st_env.pop("PYTHONHOME", None)
                    st_env.pop("PYTHONPATH", None)
                else:
                    st_prefix = [st_bin]
            else:
                st_prefix = [st_bin]

            target_path = os.path.dirname(model_path) if int(model.get("shards") or 1) > 1 else model_path
            ctx_k = f"{max(8, ctx // 1024)}k"
            kv_arg = "q4_0" if kv in ("iso3", "q4_0", "turbo2", "turboquant_iso3") else ("int8" if kv in ("iso4", "q8_0", "int8", "turboquant_iso4") else "fp16")
            cmd = [
                *st_prefix, "launch", "--restart",
                "--model", m_arg,
                "--family", family,
                "--model-path", target_path,
                "--data-dir", cfg.strata_data_dir,
                "--context", ctx_k,
                "--kv", kv_arg,
                "--parallel", "1",
                "--vision", "off",
                "--tune", "skip",
                "--access", "local",
                "--port", str(port),
                "--no-api-key",
                "--no-tui",
                "--yes",
            ]
            if use_spec:
                cmd += ["--drafting", "dflash2" if family == "qwen" else "mtp"]
            else:
                cmd += ["--drafting", "off"]
            return EngineLaunchSpec(
                engine_id="cosmic_compress",
                internal_driver="compress_core",
                command=cmd,
                env=st_env,
                port=port,
                base_url=f"http://127.0.0.1:{port}",
                stop_command=[*st_prefix, "launch", "--stop"],
                supports_anthropic_native=True,
                resolved_options={"mode": mode, "family": family, "model_arg": m_arg, "context": ctx_k, "kv": kv_arg},
            )

    if engine_id == "vllm":
        vl_py = bins["vllm_python"]
        if not vl_py:
            raise RuntimeError("vLLM 官方运行环境未安装")
        cmd = [
            vl_py, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--dtype", "float16",
            "--gpu-memory-utilization", str(cfg.gpu_memory_utilization),
            "--max-model-len", str(min(ctx, 32768)),
            "--enforce-eager",
        ]
        return EngineLaunchSpec(
            engine_id="vllm",
            internal_driver="vllm_core",
            command=cmd,
            env=env,
            port=port,
            base_url=f"http://127.0.0.1:{port}",
            supports_anthropic_native=False,
            resolved_options={"mode": mode, "context_length": min(ctx, 32768), "turboquant_preset": kv},
        )

    lc_bin = bins["llamacpp"]
    if not lc_bin:
        raise RuntimeError("通用 CUDA 推理核心尚未就绪，请前往「硬件」页一键部署。")
    caps = probe_llama_server_caps(lc_bin)
    cmd, lc_env, opts = _build_native_llama_cmd(
        lc_bin=lc_bin,
        model=model,
        engine_id=engine_id,
        port=port,
        ctx=ctx,
        kv=kv,
        caps=caps,
        total_vram_gib=float(model.get("host_vram_gib") or 0.0),
    )
    opts["mode"] = mode
    return EngineLaunchSpec(
        engine_id=engine_id,
        internal_driver="native_cuda_core",
        command=cmd,
        env=lc_env,
        port=port,
        base_url=f"http://127.0.0.1:{port}",
        supports_anthropic_native=False,
        resolved_options=opts,
    )
