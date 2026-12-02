from __future__ import annotations

import math
import os
import platform
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import CosmicConfig, has_multi_turboquant
from ..library import read_gguf_metadata
from ..runtimes import get_install_states, probe_llama_server_caps

# Customer-facing modes/engines (internal runtime names are NEVER exposed externally)
ENGINE_ORDER_WIN = ["cosmic_turbo", "cosmic_compress", "vllm", "standard"]
ENGINE_ORDER_MACOS = ["cosmic_turbo", "cosmic_compress", "vllm", "standard"]
ENGINE_ORDER_LINUX = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm", "standard"]
_SYS_LOW = platform.system().lower()
ENGINE_ORDER = ENGINE_ORDER_LINUX if _SYS_LOW == "linux" else (ENGINE_ORDER_MACOS if _SYS_LOW == "darwin" else ENGINE_ORDER_WIN)

PUBLIC_ENGINE_ALIAS: dict[str, str] = {
    "cosmic_turbo": "cosmic_turbo",
    "cosmic_mlx": "cosmic_turbo",
    "apple_mlx": "cosmic_turbo",
    "rapid_mlx": "cosmic_turbo",
    "vllm_mlx": "cosmic_turbo",
    "omlx": "cosmic_turbo",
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
    "cosmic_turbo": "Cosmic 苹果超频引擎" if _SYS_LOW == "darwin" else "Cosmic 极速狂飙模式",
    "cosmic_compress": "Cosmic 超级压缩引擎" if _SYS_LOW == "darwin" else "Cosmic 超级压缩模式",
    "cosmic_universe": "压缩宇宙模式",
    "vllm": "Cosmic 高并发引擎",
    "standard": "Cosmic 通用引擎",
}


def resolve_edition(edition: str | None = None) -> str:
    if edition:
        low = edition.lower().strip()
        if low in ("windows", "linux", "macos"):
            return low
        if low in ("mac", "darwin", "osx"):
            return "macos"
    env_ed = (os.environ.get("COSMICVLLM_EDITION") or "").strip().lower()
    if env_ed in ("windows", "linux", "macos"):
        return env_ed
    if env_ed in ("mac", "darwin", "osx"):
        return "macos"
    sys_name = platform.system().lower()
    if sys_name == "linux":
        return "linux"
    if sys_name == "darwin":
        return "macos"
    return "windows"


def get_performance_modes(edition: str | None = None) -> list[dict[str, Any]]:
    ed = resolve_edition(edition)
    if ed == "macos":
        return [
            {
                "id": "max_speed",
                "name": "Cosmic 苹果超频",
                "en_name": "Cosmic Apple Turbo",
                "target_tps": "45 – 220+ tok/s (2–3× 加速)",
                "tagline": "Apple Silicon 专属 MLX 超频加速 · 块级投机解码 + 连续批处理 + Radix 前缀缓存，统一内存零拷贝直出",
                "preferred_engines": ["cosmic_turbo", "cosmic_compress", "vllm", "standard"],
                "defaults": {"context_length": 32768, "kv_cache": "auto", "speculative": True},
            },
            {
                "id": "balanced",
                "name": "Cosmic 超级压缩",
                "en_name": "Cosmic Compress",
                "target_tps": "25 – 120+ tok/s",
                "tagline": "4-bit KV 极限压缩 + SSD 分级前缀缓存，16GB/24GB Mac 也能稳跑 64K–128K 长上下文与大参数模型",
                "preferred_engines": ["cosmic_compress", "cosmic_turbo", "standard", "vllm"],
                "defaults": {"context_length": 65536, "kv_cache": "q4_0", "speculative": True},
            },
            {
                "id": "memory_tier",
                "name": "统一内存越级",
                "en_name": "Unified SSD Tier",
                "target_tps": "12 – 55+ tok/s",
                "tagline": "统一内存 + MoE 磁盘流式加载与分页 KV 缓存，大内存 Mac Studio / MacBook Pro 轻松冲击 70B–235B 模型",
                "preferred_engines": ["cosmic_compress", "cosmic_turbo", "standard"],
                "defaults": {"context_length": 32768, "kv_cache": "q4_0", "speculative": True},
            },
        ]
    modes: list[dict[str, Any]] = [
        {
            "id": "max_speed",
            "name": "Cosmic 极速狂飙",
            "en_name": "Cosmic Turbo",
            "target_tps": "50 – 180+ tok/s",
            "tagline": "全自动显存/内存分层规划 · 全 Attention 锁显存 + 智能 MoE 专家分层 + FlashAttention-2，一键跑满显卡极限",
            "preferred_engines": ["cosmic_turbo", "cosmic_compress", "standard", "vllm"],
            "defaults": {"context_length": 32768, "kv_cache": "auto", "speculative": True},
        },
        {
            "id": "balanced",
            "name": "Cosmic 超级压缩",
            "en_name": "Cosmic Compress",
            "target_tps": "30 – 100+ tok/s",
            "tagline": "极限 KV 压缩 (Q4) + 长上下文省显存分层，有限显存轻松拉满 64K–128K 上下文与百亿级模型",
            "preferred_engines": ["cosmic_compress", "cosmic_turbo", "vllm", "standard"],
            "defaults": {"context_length": 65536, "kv_cache": "q4_0", "speculative": True},
        },
        {
            "id": "memory_tier",
            "name": "压缩宇宙越级" if ed == "linux" else "超大内存越级",
            "en_name": "Cosmic Universe" if ed == "linux" else "Memory Tier",
            "target_tps": "12 – 45+ tok/s" if ed == "linux" else "8 – 35+ tok/s",
            "tagline": (
                "Linux 专属大内存压榨 + NUMA 多线程亲和，全自动把海量专家分层至系统内存，冲刺 125B–671B 超大模型"
                if ed == "linux"
                else "显存 + 内存全自动联合池化，把超大模型稳定压入本机显存与系统内存，杜绝爆内存卡死"
            ),
            "preferred_engines": (
                ["cosmic_universe", "cosmic_compress", "cosmic_turbo", "standard"]
                if ed == "linux"
                else ["cosmic_compress", "cosmic_turbo", "standard"]
            ),
            "defaults": {"context_length": 32768, "kv_cache": "q4_0", "speculative": True},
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
    mlx_bin = bins.get("cosmic_mlx")

    has_cuda_gguf = bool(lc_bin and os.path.isfile(lc_bin))
    has_mac_mlx = bool(mlx_bin and os.path.isfile(mlx_bin))
    vllm_ok = has_mac_mlx if ed == "macos" else bool(vl_py and os.path.isfile(vl_py))
    tq_ok = has_mac_mlx if ed == "macos" else has_multi_turboquant(vl_py)
    install_states = get_install_states()

    if ed == "macos":
        mac_turbo_ok = has_mac_mlx or has_cuda_gguf
        mac_turbo_tier = "dedicated" if has_mac_mlx else ("native_builtin" if has_cuda_gguf else "not_installed")
        mac_turbo_status = "Apple MLX 超频核心就绪 (2–3×)" if has_mac_mlx else ("内置 Metal 核心就绪 · 可一键升级 MLX 超频" if has_cuda_gguf else "待部署 · 点击一键安装")
        mac_comp_status = "MLX 4-bit KV & SSD 缓存就绪" if has_mac_mlx else ("内置 Metal 压缩核心就绪" if has_cuda_gguf else "待部署 · 点击一键安装")
        return [
            {
                "id": "cosmic_turbo",
                "name": "Cosmic 苹果超频引擎",
                "role": "Apple Silicon 专属 · 2–3× 极速推理核心",
                "description": "专为 Apple M1–M5 芯片深度打造：统一内存零拷贝 + 块级投机解码 + Radix 前缀缓存 + 连续批处理，较常规方案提速 2–3 倍，原生兼容 OpenAI & Anthropic 双协议。",
                "available": mac_turbo_ok,
                "bundled": has_cuda_gguf or has_mac_mlx,
                "runtime_tier": mac_turbo_tier,
                "status_label": mac_turbo_status,
                "installable": not has_mac_mlx,
                "install_state": install_states.get("cosmic_turbo"),
                "binary": "Cosmic Apple MLX Turbo Core" if has_mac_mlx else ("Cosmic Apple Metal Core" if has_cuda_gguf else None),
                "version": "v2.9 · Apple MLX 超频" if has_mac_mlx else ("v2.9 · Metal 加速" if has_cuda_gguf else "待安装"),
                "formats": ["mlx", "safetensors", "gguf"] if has_mac_mlx else ["gguf"],
                "supports_anthropic": has_mac_mlx,
                "supports_moe_offload": True,
                "supports_speculative": True,
                "min_driver": "macOS 14+ (Apple Silicon Metal)",
                "platforms": ["macOS Apple Silicon 专属"],
                "edition_scope": "macos",
            },
            {
                "id": "cosmic_compress",
                "name": "Cosmic 超级压缩引擎",
                "role": "统一内存 4-bit KV & SSD 分级核心",
                "description": "自动开启 4-bit KV 极限压缩、SSD 分级前缀缓存与 MoE 磁盘流式加载，16GB/24GB Mac 也能稳跑 64K–128K 长上下文与大参数模型。",
                "available": mac_turbo_ok,
                "bundled": has_cuda_gguf or has_mac_mlx,
                "runtime_tier": mac_turbo_tier,
                "status_label": mac_comp_status,
                "installable": not has_mac_mlx,
                "install_state": install_states.get("cosmic_compress"),
                "binary": "Cosmic Apple Compress Core" if mac_turbo_ok else None,
                "version": "v2.9 · 4-bit KV & SSD" if has_mac_mlx else ("v2.9 · Metal KV 压缩" if has_cuda_gguf else "待安装"),
                "formats": ["mlx", "safetensors", "gguf"] if has_mac_mlx else ["gguf"],
                "supports_anthropic": has_mac_mlx,
                "supports_moe_offload": True,
                "supports_speculative": True,
                "min_driver": "macOS 14+ (Apple Silicon Metal)",
                "platforms": ["macOS Apple Silicon"],
                "edition_scope": "macos",
            },
            {
                "id": "vllm",
                "name": "Cosmic 高并发引擎",
                "role": "多用户连续批处理与 Paged KV 服务",
                "description": "基于 Apple Silicon 连续批处理与分页 KV 缓存，支撑团队多路并发与 Coding Agent 持续长会话高吞吐调用。",
                "available": has_mac_mlx,
                "bundled": False,
                "runtime_tier": "dedicated" if has_mac_mlx else "not_installed",
                "status_label": "高并发 MLX 引擎就绪" if has_mac_mlx else "点击一键部署苹果超频组件",
                "installable": not has_mac_mlx,
                "install_state": install_states.get("vllm"),
                "binary": "Cosmic High-Concurrency MLX" if has_mac_mlx else None,
                "version": "v2.9 · 连续批处理" if has_mac_mlx else "待部署",
                "formats": ["mlx", "safetensors"],
                "supports_anthropic": has_mac_mlx,
                "supports_moe_offload": True,
                "supports_speculative": True,
                "turboquant_ready": has_mac_mlx,
                "min_driver": "macOS 14+ (Apple Silicon Metal)",
                "platforms": ["macOS Apple Silicon", "Windows / Linux"],
                "edition_scope": "all",
            },
            {
                "id": "standard",
                "name": "Cosmic 通用引擎",
                "role": "全格式 GGUF Apple Metal 稳态核心",
                "description": "预装原生 Apple Silicon Metal GPU 加速核心，开箱即跑任意 GGUF 稠密与稀疏模型，支持全参数精细调优。",
                "available": has_cuda_gguf,
                "bundled": has_cuda_gguf,
                "runtime_tier": "native_builtin" if has_cuda_gguf else "not_installed",
                "status_label": "内置 Apple Metal 核心就绪" if has_cuda_gguf else "未安装 · 可一键部署",
                "installable": not has_cuda_gguf,
                "install_state": install_states.get("standard"),
                "binary": "Cosmic Standard Metal Core" if has_cuda_gguf else None,
                "version": "v2.9 · Apple Metal 4" if has_cuda_gguf else "待安装",
                "formats": ["gguf"],
                "supports_anthropic": False,
                "supports_moe_offload": True,
                "supports_speculative": False,
                "min_driver": "macOS 14+ (Apple Silicon Metal)",
                "platforms": ["macOS Apple Silicon", "Windows / Linux"],
                "edition_scope": "all",
            },
        ]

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
            "version": "v2.9 · Turbo" if ft_bin else ("v2.9 · CUDA 加速就绪" if has_cuda_gguf else "待安装"),
            "formats": ["gguf", "safetensors"] if ft_bin else ["gguf"],
            "supports_anthropic": bool(ft_bin),
            "supports_moe_offload": True,
            "supports_speculative": True,
            "min_driver": "535+ (CUDA 12/13)",
            "platforms": ["Windows 独立版", "Linux 独立版", "macOS 独立版"],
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
            "version": "v2.9 · Compress" if st_bin else ("v2.9 · 分级压缩就绪" if has_cuda_gguf else "待安装"),
            "formats": ["gguf"],
            "supports_anthropic": bool(st_bin),
            "supports_moe_offload": True,
            "supports_speculative": True,
            "min_driver": "535+ (CUDA 12/13)",
            "platforms": ["Windows 独立版", "Linux 独立版", "macOS 独立版"],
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
            else "Linux 原生大内存内核专属（支持 64GB–1TB+ 越级跑 671B 超大模型）。Windows 节点可通过公网穿透直接联动你的 Linux 算力机，或一键下载 Cosmic vLLM Linux 版。"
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
            ("v2.9 · 专用内核" if kt_bin else ("v2.9 · Linux 分层内核就绪" if has_cuda_gguf else "待安装"))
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
            "name": "Cosmic 高并发引擎",
            "role": "企业高并发 Safetensors 引擎",
            "description": "工业级分页注意力连续批处理，面向多用户高并发 API 吞吐与原始 Safetensors 目录权重。",
            "available": vllm_ok,
            "bundled": False,
            "runtime_tier": "dedicated" if vllm_ok else "not_installed",
            "status_label": "Cosmic 高并发引擎已就绪" if vllm_ok else "需部署组件 (仅 Safetensors)",
            "installable": not vllm_ok,
            "install_state": install_states.get("vllm"),
            "binary": "Cosmic High-Concurrency Runtime" if vllm_ok else None,
            "version": "Cosmic 集群 + KV 压缩" if (vllm_ok and tq_ok) else ("Cosmic 集群已就绪" if vllm_ok else "未安装"),
            "formats": ["safetensors"],
            "supports_anthropic": False,
            "supports_moe_offload": False,
            "supports_speculative": True,
            "turboquant_ready": tq_ok,
            "min_driver": "535+ (CUDA 12/13)",
            "platforms": ["Windows 独立版", "Linux 独立版", "macOS 独立版"],
            "edition_scope": "both",
        },
        {
            "id": "standard",
            "name": "Cosmic 通用引擎",
            "role": "全格式 GGUF 通用稳态核心",
            "description": "轻量原生 C++/CUDA 核心，广泛兼容各类 GGUF 稠密与稀疏模型，开箱即用、显存余量稳定。",
            "available": std_ok,
            "bundled": std_ok,
            "runtime_tier": std_tier,
            "status_label": std_status,
            "installable": not std_ok,
            "install_state": install_states.get("standard"),
            "binary": "Cosmic Standard GGUF Core" if std_ok else None,
            "version": "v2.9 · CUDA 标准版" if std_ok else "待安装",
            "formats": ["gguf"],
            "supports_anthropic": False,
            "supports_moe_offload": True,
            "supports_speculative": False,
            "min_driver": "535+ (CUDA 12+)",
            "platforms": ["Windows 独立版", "Linux 独立版", "macOS 独立版"],
            "edition_scope": "both",
        },
    ])
    return engines


def pick_engine_for_model(model: dict[str, Any], mode: str, requested_engine: str | None, cfg: CosmicConfig) -> str:
    bins = cfg.resolved_binaries()
    has_gguf_core = bool(bins["llamacpp"] and os.path.isfile(bins["llamacpp"]))
    has_mac_mlx = bool(bins.get("cosmic_mlx") and os.path.isfile(str(bins.get("cosmic_mlx"))))
    is_mac = resolve_edition() == "macos"
    avail = {
        "cosmic_turbo": bool(bins["freetoken"]) or has_mac_mlx or has_gguf_core,
        "cosmic_compress": bool(bins["strata"]) or has_mac_mlx or has_gguf_core,
        "cosmic_universe": (bool(bins["kt"]) or has_gguf_core) and platform.system().lower() == "linux",
        "vllm": has_mac_mlx if is_mac else bool(bins["vllm_python"]),
        "standard": has_gguf_core,
    }
    fmt = model.get("format", "gguf")
    norm_req = to_public_engine_id(requested_engine) if requested_engine and requested_engine != "auto" else None
    if norm_req and avail.get(norm_req):
        if fmt == "mlx":
            if has_mac_mlx and norm_req in ("cosmic_turbo", "cosmic_compress", "vllm"):
                return norm_req
            if has_mac_mlx:
                return "cosmic_turbo"
        elif fmt == "safetensors" and norm_req in ("cosmic_compress", "standard"):
            if is_mac and has_mac_mlx:
                return "cosmic_compress" if norm_req == "cosmic_compress" else "cosmic_turbo"
            if avail["vllm"]:
                return "vllm"
        else:
            return norm_req

    low = (model.get("name", "") + " " + model.get("path", "")).lower()
    is_moe = bool(model.get("is_moe"))
    size_gib = float(model.get("size_gib") or 0.0)

    if fmt == "mlx":
        if has_mac_mlx:
            return "cosmic_compress" if mode == "balanced" else "cosmic_turbo"
        raise RuntimeError("请先在「引擎与组件」页一键部署「Cosmic 苹果超频引擎」，即可 2–3× 极速运行 MLX 权重！")

    if fmt == "safetensors":
        if is_mac and has_mac_mlx:
            return "cosmic_compress" if mode == "balanced" else "cosmic_turbo"
        if avail["vllm"]:
            return "vllm"
        if bins["freetoken"]:
            return "cosmic_turbo"
        if is_mac:
            raise RuntimeError("请先在「引擎与组件」页一键部署「Cosmic 苹果超频引擎」，即可在 Apple Silicon 上直接极速运行该目录权重！")
        raise RuntimeError("未安装支持 Safetensors 目录格式的运行核心（请先在「引擎与组件」页一键部署 Cosmic 高并发引擎，或下载 GGUF 模型直接运行）")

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


def _estimate_kv_gib(
    ctx: int,
    kv_type: str,
    block_count: int,
    kv_heads: int,
    is_hybrid_ssm: bool,
    parallel_slots: int,
) -> float:
    """Estimate KV cache + recurrent SSM state VRAM in GiB."""
    bytes_per_el = 0.56 if kv_type == "q4_0" else (1.06 if kv_type == "q8_0" else 2.0)
    # Hybrid SSM+Attention models (e.g. Qwen3.5/3.6-MoE) only run full KV attention on ~25% of layers
    effective_attn_layers = max(4, round(block_count * 0.25)) if is_hybrid_ssm else max(16, block_count)
    head_dim = 128
    kv_bytes = 2 * effective_attn_layers * max(1, kv_heads) * head_dim * max(2048, ctx) * bytes_per_el * max(1, parallel_slots)
    ssm_bytes = (0.22 * (1024 ** 3) * max(1, parallel_slots)) if is_hybrid_ssm else 0.0
    return round((kv_bytes + ssm_bytes) / (1024 ** 3), 2)


def plan_auto_offload(
    model: dict[str, Any],
    engine_id: str,
    ctx: int,
    kv_request: str = "auto",
    total_vram_gib: float = 0.0,
    free_vram_gib: float = 0.0,
    free_ram_gib: float = 0.0,
    total_ram_gib: float = 0.0,
    cpu_threads: int = 0,
    engine_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute optimal VRAM/RAM offload plan for MoE & dense GGUF models.

    Calibrated against live RTX 3080 20GB & RTX 5080 16GB measurements:
    - Pins 100% of Attention / SSM / Shared Experts / KV Cache in GDDR VRAM.
    - Offloads ONLY overflow routed MoE expert layers via --n-cpu-moe N (never full layers).
    - Right-sizes --parallel (-np) and batch (-b/-ub) to avoid wasting 2–4 GiB on unused slots.
    """
    cfg_ov = engine_config or {}
    gmeta: dict[str, Any] = {}
    mpath = str(model.get("path") or "")
    if mpath and mpath.lower().endswith(".gguf") and os.path.isfile(mpath):
        gmeta = read_gguf_metadata(mpath)

    size_gib = float(model.get("size_gib") or 0.0)
    block_count = int(model.get("block_count") or gmeta.get("block_count") or 40)
    expert_count = int(model.get("expert_count") or gmeta.get("expert_count") or 0)
    is_moe = bool(model.get("is_moe") or expert_count > 1)
    is_hybrid_ssm = bool(model.get("is_hybrid_ssm") or gmeta.get("is_hybrid_ssm"))
    kv_heads = int(model.get("kv_heads") or gmeta.get("kv_heads") or (2 if is_hybrid_ssm else 8))

    tot_vram = float(total_vram_gib or model.get("host_vram_gib") or 0.0)
    avail_vram = float(free_vram_gib or 0.0)
    if avail_vram <= 0.2 and tot_vram > 0:
        avail_vram = max(0.0, tot_vram - 1.1)

    if engine_id == "cosmic_turbo":
        usable_vram = min(max(0.0, avail_vram - 0.65), tot_vram * 0.95) if tot_vram > 0 else 0.0
    elif engine_id == "cosmic_compress":
        usable_vram = min(max(0.0, avail_vram - 1.10), tot_vram * 0.89) if tot_vram > 0 else 0.0
    else:
        usable_vram = min(max(0.0, avail_vram - 0.90), tot_vram * 0.91) if tot_vram > 0 else 0.0

    # Determine KV cache precision
    kv_req_low = (kv_request or "auto").strip().lower()
    if cfg_ov.get("kv_cache_type"):
        kv_type = str(cfg_ov["kv_cache_type"]).strip().lower()
    elif engine_id in ("cosmic_compress", "cosmic_universe"):
        kv_type = "q4_0"
    elif kv_req_low in ("iso3", "q4_0", "turbo2", "turboquant_iso3", "q4"):
        kv_type = "q4_0"
    elif kv_req_low in ("iso4", "q8_0", "int8", "turboquant_iso4", "q8"):
        kv_type = "q8_0"
    elif kv_req_low in ("fp16", "f16"):
        kv_type = "f16"
    else:
        # Auto KV selection: use q4_0 when model approaches/exceeds VRAM or long context >= 32K
        kv_type = "q4_0" if (size_gib > max(usable_vram - 2.2, 0.0) or ctx >= 32768) else "q8_0"

    # Compact compute scratch buffer avoids burning 2+ GiB on 12–16GB GPUs
    if cfg_ov.get("batch_size") is not None:
        batch_size = max(256, min(8192, int(cfg_ov["batch_size"])))
    else:
        batch_size = 1024 if (0 < tot_vram <= 12.5) else 2048
    if cfg_ov.get("ubatch_size") is not None:
        ubatch_size = max(128, min(batch_size, int(cfg_ov["ubatch_size"])))
    else:
        ubatch_size = 256 if (0 < tot_vram <= 12.5) else 512

    compute_buf_gib = 0.75 if ubatch_size <= 256 else (1.05 if ubatch_size <= 512 else 1.85)

    # Parallel slots: default llama-server allocates 4 slots (wasting 2–4 GiB SSM/KV!)
    # Use 1 slot when VRAM is tight or model overflows VRAM; 2 slots when model fits comfortably
    if cfg_ov.get("parallel") is not None:
        parallel_slots = max(1, min(8, int(cfg_ov["parallel"])))
    else:
        fits_comfortably = (usable_vram > 0) and (size_gib + compute_buf_gib + 2.5 < usable_vram)
        parallel_slots = 2 if fits_comfortably else 1

    kv_gib = _estimate_kv_gib(ctx, kv_type, block_count, kv_heads, is_hybrid_ssm, parallel_slots)
    overhead_gib = compute_buf_gib + kv_gib
    vram_for_weights = max(0.0, usable_vram - overhead_gib)

    logical_cpus = int(cpu_threads or os.cpu_count() or 8)
    # Give MoE CPU-offload more physical/SMT threads (up to 12 on 16-thread CPUs) while reserving 4 threads for UI/OS
    auto_threads = max(4, min(16, logical_cpus - 4)) if logical_cpus >= 10 else max(4, logical_cpus // 2)
    phys_threads = int(cfg_ov.get("threads") or auto_threads)

    n_gpu_layers = 99
    n_cpu_moe: int | None = None
    all_cpu_moe = False
    offload_mode = "full_gpu"
    vram_est_gib = round(min(tot_vram, size_gib + overhead_gib) if tot_vram > 0 else 0.0, 2)
    ram_est_gib = 0.6

    # Honor explicit power-user overrides in standard mode
    if cfg_ov.get("n_gpu_layers") is not None:
        n_gpu_layers = max(0, int(cfg_ov["n_gpu_layers"]))
    if cfg_ov.get("n_cpu_moe") is not None and str(cfg_ov["n_cpu_moe"]).strip() != "":
        n_cpu_moe = max(0, min(block_count, int(cfg_ov["n_cpu_moe"])))

    if tot_vram <= 0.5:
        n_gpu_layers = 0
        offload_mode = "cpu_only"
        vram_est_gib = 0.0
        ram_est_gib = round(size_gib + kv_gib + 1.0, 2)
    elif n_cpu_moe is not None:
        offload_mode = "moe_tiered" if n_cpu_moe > 0 else "full_gpu"
        moe_per_layer = (size_gib * 0.85) / max(1, block_count)
        ram_est_gib = round(n_cpu_moe * moe_per_layer + 0.8, 2)
        vram_est_gib = round(max(1.0, size_gib - n_cpu_moe * moe_per_layer + overhead_gib), 2)
    elif size_gib > vram_for_weights and size_gib > 0.5:
        if is_moe:
            moe_total_gib = size_gib * 0.85
            moe_per_layer = moe_total_gib / max(1, block_count)
            overflow_gib = size_gib - vram_for_weights
            if engine_id == "cosmic_universe" and size_gib >= tot_vram * 1.85:
                all_cpu_moe = True
                n_cpu_moe = block_count
                offload_mode = "moe_all_cpu"
                vram_est_gib = round(size_gib * 0.15 + overhead_gib, 2)
                ram_est_gib = round(moe_total_gib + 1.0, 2)
            else:
                calc_ncmoe = min(block_count, max(1, math.ceil(overflow_gib / max(0.05, moe_per_layer))))
                n_cpu_moe = calc_ncmoe
                all_cpu_moe = calc_ncmoe >= block_count
                offload_mode = "moe_all_cpu" if all_cpu_moe else "moe_tiered"
                offloaded_gib = calc_ncmoe * moe_per_layer
                vram_est_gib = round(max(1.2, size_gib - offloaded_gib + overhead_gib), 2)
                ram_est_gib = round(offloaded_gib + 0.8, 2)
        else:
            # Dense model exceeding VRAM -> explicit layer split prevents slow Windows Shared GPU spill
            per_layer = size_gib / max(1, block_count)
            gpu_layers = max(0, min(block_count, int(vram_for_weights / max(0.05, per_layer))))
            n_gpu_layers = gpu_layers
            offload_mode = "dense_split"
            vram_est_gib = round(gpu_layers * per_layer + overhead_gib, 2)
            ram_est_gib = round(max(0.8, (block_count - gpu_layers) * per_layer + 0.8), 2)

    # Human-readable summary + memory pressure warning
    warning = ""
    if free_ram_gib > 0 and ram_est_gib > max(0.5, free_ram_gib - 0.8):
        warning = (
            f"当前系统空闲内存约 {free_ram_gib:.1f} GB，模型内存分层预计需 {ram_est_gib:.1f} GB；"
            "建议关闭占用内存的大型程序或调小上下文，避免触发硬盘虚拟内存掉速。"
        )
    elif tot_vram > 0 and avail_vram > 0 and avail_vram < tot_vram * 0.65:
        warning = (
            f"检测到本机显存正被其他应用占用（总 {tot_vram:.1f} GB / 当前空闲 {avail_vram:.1f} GB），"
            "已按实时空闲显存自动规划分层，确保不爆显存、不卡桌面。"
        )

    if offload_mode == "full_gpu":
        summary = f"全模型 {block_count} 层 100% 锁显存 · KV {kv_type.upper()} · {ctx // 1024}K 上下文 · {parallel_slots} 并发槽"
    elif offload_mode == "moe_tiered":
        gpu_moe = max(0, block_count - int(n_cpu_moe or 0))
        summary = (
            f"全 {block_count} 层 Attention/共享专家锁显存 · {gpu_moe} 层热专家驻留显存 + 仅 {n_cpu_moe}/{block_count} 层路由专家分层内存"
            f" · KV {kv_type.upper()} · {ctx // 1024}K 上下文"
        )
    elif offload_mode == "moe_all_cpu":
        summary = f"全 {block_count} 层 Attention/共享专家与 KV 锁显存 · 路由专家全部分层至系统内存 · KV {kv_type.upper()} · {ctx // 1024}K 上下文"
    elif offload_mode == "dense_split":
        summary = f"稠密模型自动分层：{n_gpu_layers}/{block_count} 层驻留显存 + 其余分层内存 · KV {kv_type.upper()} · {ctx // 1024}K 上下文"
    else:
        summary = f"纯 CPU 内存模式 · {phys_threads} 线程 · KV {kv_type.upper()} · {ctx // 1024}K 上下文"

    return {
        "engine_id": engine_id,
        "offload_mode": offload_mode,
        "is_moe": is_moe,
        "is_hybrid_ssm": is_hybrid_ssm,
        "block_count": block_count,
        "expert_count": expert_count,
        "n_gpu_layers": n_gpu_layers,
        "n_cpu_moe": n_cpu_moe,
        "all_cpu_moe": all_cpu_moe,
        "kv_type": kv_type,
        "kv_gib": kv_gib,
        "batch_size": batch_size,
        "ubatch_size": ubatch_size,
        "parallel_slots": parallel_slots,
        "threads": phys_threads,
        "context_length": ctx,
        "vram_est_gib": vram_est_gib,
        "ram_est_gib": ram_est_gib,
        "usable_vram_gib": round(usable_vram, 2),
        "free_vram_gib": round(avail_vram, 2),
        "total_vram_gib": round(tot_vram, 2),
        "free_ram_gib": round(free_ram_gib, 2),
        "total_ram_gib": round(total_ram_gib, 2),
        "summary": summary,
        "warning": warning,
    }


def _resolve_effective_ctx(model: dict[str, Any], requested_ctx: int | None, fallback_ctx: int = 32768) -> tuple[int, bool]:
    """Resolve context_length; 0 or negative means '拉满上下文' (model native max context)."""
    native_max = int(model.get("max_context") or 0)
    if native_max < 2048:
        mpath = str(model.get("path") or "")
        if mpath and mpath.lower().endswith(".gguf") and os.path.isfile(mpath):
            native_max = int(read_gguf_metadata(mpath).get("native_context_length") or 0)
    if native_max < 2048:
        native_max = 65536
    if requested_ctx is not None and int(requested_ctx) <= 0:
        return native_max, True
    if requested_ctx is not None and int(requested_ctx) >= 2048:
        val = int(requested_ctx)
        return val, (val >= native_max)
    return max(2048, int(fallback_ctx or 32768)), False


def _fmt_ctx_label(ctx: int) -> str:
    if ctx >= 1_000_000:
        m = ctx / 1_048_576.0
        return f"{m:.1f}M".replace(".0M", "M")
    return f"{max(1, round(ctx / 1024))}K"


def estimate_gpu_bandwidth_gbs(gpu_name: str, gpu_count: int = 1) -> float:
    """Lookup real memory bandwidth (GB/s) for mainstream NVIDIA/AMD GPUs and Apple Silicon chips."""
    low = (gpu_name or "").lower()
    table = [
        ("m4 ultra", 819.0), ("m3 ultra", 819.0), ("m2 ultra", 800.0), ("m1 ultra", 800.0),
        ("m5 max", 614.0), ("m4 max", 546.0), ("m3 max", 400.0), ("m2 max", 400.0), ("m1 max", 400.0),
        ("m5 pro", 307.0), ("m4 pro", 273.0), ("m2 pro", 200.0), ("m1 pro", 200.0), ("m3 pro", 150.0),
        ("m5", 153.0), ("m4", 120.0), ("m3", 100.0), ("m2", 100.0), ("m1", 68.0),
        ("b200", 8000.0), ("h200", 4800.0), ("h100", 3350.0), ("a100", 2039.0),
        ("rtx 5090", 1792.0), ("5090", 1792.0), ("rtx pro 6000", 1792.0),
        ("rtx 4090", 1008.0), ("4090", 1008.0),
        ("rtx 5080", 960.0), ("5080", 960.0),
        ("rtx 3090", 936.0), ("3090", 936.0),
        ("rtx 5070 ti", 896.0), ("5070 ti", 896.0),
        ("l40", 864.0), ("a6000", 768.0), ("rtx 6000 ada", 960.0),
        ("rtx 3080", 760.0), ("3080", 760.0),
        ("rtx 4080", 717.0), ("4080", 717.0),
        ("rtx 5070", 672.0), ("5070", 672.0),
        ("rtx 4070 ti super", 672.0), ("4070 ti super", 672.0),
        ("rtx 4070", 504.0), ("4070", 504.0),
        ("rtx 3070", 448.0), ("3070", 448.0),
        ("rtx 5060", 448.0), ("5060", 448.0),
        ("rtx 3060", 360.0), ("3060", 360.0),
        ("rtx 4060", 272.0), ("4060", 272.0),
        ("t4", 320.0), ("l4", 300.0), ("a10", 600.0), ("v100", 900.0),
    ]
    bw = 420.0
    for key, val in table:
        if key in low:
            bw = val
            break
    # Multi-GPU tensor/layer parallelism scales sub-linearly (~1.72x per extra card)
    if gpu_count > 1:
        bw = bw * (1.0 + 0.72 * (gpu_count - 1))
    return bw


def estimate_plan_speed(
    model: dict[str, Any],
    plan: dict[str, Any],
    gpu_name: str = "",
    gpu_count: int = 1,
    total_ram_gib: float = 0.0,
) -> dict[str, Any]:
    """Calibrated speed estimate (tok/s) for a specific offload plan on the detected GPU/RAM."""
    size_gib = max(0.5, float(model.get("size_gib") or 4.0))
    is_moe = bool(plan.get("is_moe"))
    block_count = max(1, int(plan.get("block_count") or 40))
    expert_count = int(plan.get("expert_count") or 0)
    expert_used = int(model.get("expert_used_count") or (8 if expert_count >= 64 else 2))

    # Active weights read per generated token (GiB) — calibrated to real Qwen3.6-35B-A3B MXFP4/Q4 measurements
    if is_moe:
        moe_active_frac = max(0.065, min(0.22, (expert_used / max(1, expert_count)) * 1.45 + 0.045)) if expert_count > 1 else 0.09
        active_gib = max(0.55, size_gib * moe_active_frac)
    else:
        active_gib = size_gib

    tot_vram = float(plan.get("total_vram_gib") or 0.0)
    gpu_bw = estimate_gpu_bandwidth_gbs(gpu_name, max(1, gpu_count)) if tot_vram > 0.5 else 0.0
    # Dual-channel DDR5 (~50 GB/s effective MoE matvec) vs DDR4 (~36 GB/s) calibrated to RTX 5080 / RTX 3080 runs
    cpu_bw = 48.0 if ("50" in (gpu_name or "") or "40" in (gpu_name or "") or total_ram_gib >= 24) else 36.0
    if plan.get("engine_id") == "cosmic_universe":
        cpu_bw *= 1.35

    offload_mode = str(plan.get("offload_mode") or "full_gpu")
    if offload_mode == "full_gpu" and gpu_bw > 0:
        if is_moe:
            t_ms = (active_gib / gpu_bw) * 1000.0 * 1.38 + 0.85
        else:
            t_ms = (active_gib / gpu_bw) * 1000.0 * 1.24 + 0.55
        note = f"全权重驻留显存 · 跑满 {gpu_name or 'GPU'} 带宽"
    elif offload_mode == "moe_tiered" and gpu_bw > 0:
        ncmoe = int(plan.get("n_cpu_moe") or 0)
        cpu_frac = min(1.0, max(0.0, ncmoe / block_count)) * 0.85
        gpu_frac = 1.0 - cpu_frac
        t_ms = (active_gib * gpu_frac / gpu_bw) * 1000.0 * 1.45 + (active_gib * cpu_frac / cpu_bw) * 1000.0 * 1.15
        note = f"{block_count - ncmoe}/{block_count} 层专家锁显存 · 仅 {ncmoe} 层走内存"
    elif offload_mode == "moe_all_cpu" and gpu_bw > 0:
        t_ms = (active_gib * 0.16 / gpu_bw) * 1000.0 * 1.45 + (active_gib * 0.84 / cpu_bw) * 1000.0 * 1.12
        note = "全 Attention/KV 锁显存 · 路由专家全走大内存越级"
    elif offload_mode == "dense_split" and gpu_bw > 0:
        ngl = int(plan.get("n_gpu_layers") or 0)
        gpu_frac = min(1.0, max(0.0, ngl / block_count))
        cpu_frac = 1.0 - gpu_frac
        t_ms = (active_gib * gpu_frac / gpu_bw) * 1000.0 * 1.45 + (active_gib * cpu_frac / (cpu_bw * 0.82)) * 1000.0 * 1.25
        note = f"稠密分层 {ngl}/{block_count} 层在显卡 · 其余层走内存"
    else:
        t_ms = (active_gib / max(18.0, cpu_bw * 0.78)) * 1000.0 * 1.3
        note = "纯 CPU 内存推理"

    # Standard engine without Cosmic auto-offload on an overflowing model suffers shared-memory / full-layer spill
    if plan.get("engine_id") == "standard" and tot_vram > 0.5 and size_gib > max(0.5, float(plan.get("free_vram_gib") or tot_vram) - 1.2):
        # Naive default spills full layers or hits Windows Shared GPU Memory (~2.5-3.5x slower)
        t_ms *= 2.45
        note = "传统默认无精细 MoE 分层 · 超显存易溢至共享显存掉速"

    mid = max(1.5, min(480.0, 1000.0 / max(1.8, t_ms)))
    lo = max(1.0, round(mid * 0.84, 1))
    hi = max(lo + 1.0, round(mid * 1.16, 1))
    range_str = f"~{int(round(lo))}–{int(round(hi))} tok/s" if mid >= 10 else f"~{lo:.1f}–{hi:.1f} tok/s"
    return {
        "estimated_tps_low": lo,
        "estimated_tps_high": hi,
        "estimated_tps_mid": round(mid, 1),
        "estimated_tps_range": range_str,
        "speed_note": note,
        "gpu_bandwidth_gbs": round(gpu_bw, 0),
    }


def estimate_mode_speeds(
    model: dict[str, Any],
    hw: dict[str, Any],
    context_length: int | None = None,
    edition: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute side-by-side hardware-aware speed estimates for all modes on THIS machine."""
    ed = resolve_edition(edition)
    gpus = hw.get("gpus") or []
    gpu_name = str(gpus[0].get("name") or "") if gpus else ""
    gpu_count = len(gpus)
    free_vram_gib = sum(float(g.get("vram_free_mib") or 0.0) for g in gpus) / 1024.0
    total_vram_gib = float(hw.get("total_vram_gib") or 0.0)
    ram = hw.get("ram") or {}
    free_ram_gib = float(ram.get("available_gib") or 0.0)
    total_ram_gib = float(ram.get("total_gib") or 0.0)
    cpu_threads = int(hw.get("cpu_threads") or os.cpu_count() or 8)
    ctx, _is_max = _resolve_effective_ctx(model, context_length, 32768)

    order = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard", "vllm"] if ed == "linux" else ["cosmic_turbo", "cosmic_compress", "standard", "vllm"]
    out: dict[str, dict[str, Any]] = {}
    for eid in order:
        if eid == "vllm":
            v_ok = total_vram_gib > 0.5 and float(model.get("size_gib") or 0.0) <= total_vram_gib * 0.90
            base_plan = plan_auto_offload(
                model=model, engine_id="cosmic_turbo", ctx=ctx, kv_request="auto",
                total_vram_gib=total_vram_gib, free_vram_gib=free_vram_gib,
                free_ram_gib=free_ram_gib, total_ram_gib=total_ram_gib, cpu_threads=cpu_threads,
            )
            sp = estimate_plan_speed(model, base_plan, gpu_name=gpu_name, gpu_count=gpu_count, total_ram_gib=total_ram_gib)
            if not v_ok:
                out[eid] = {
                    "engine_id": eid,
                    "engine_label": engine_display_name(eid),
                    "estimated_tps_range": "需 Safetensors 且装入显存",
                    "estimated_tps_mid": 0.0,
                    "speed_note": "vLLM 适合多并发且模型完全装入显存（不支持 GGUF 内存分层）",
                    "vram_est_gib": base_plan["vram_est_gib"],
                    "ram_est_gib": 1.0,
                    "offload_mode": "vram_only",
                }
            else:
                out[eid] = {
                    "engine_id": eid,
                    "engine_label": engine_display_name(eid),
                    "estimated_tps_range": sp["estimated_tps_range"],
                    "estimated_tps_mid": sp["estimated_tps_mid"],
                    "speed_note": "PagedAttention 高并发吞吐（需 Safetensors 权重）",
                    "vram_est_gib": base_plan["vram_est_gib"],
                    "ram_est_gib": 1.0,
                    "offload_mode": "full_gpu",
                }
            continue
        p = plan_auto_offload(
            model=model, engine_id=eid, ctx=ctx, kv_request="auto",
            total_vram_gib=total_vram_gib, free_vram_gib=free_vram_gib,
            free_ram_gib=free_ram_gib, total_ram_gib=total_ram_gib, cpu_threads=cpu_threads,
        )
        sp = estimate_plan_speed(model, p, gpu_name=gpu_name, gpu_count=gpu_count, total_ram_gib=total_ram_gib)
        out[eid] = {
            "engine_id": eid,
            "engine_label": engine_display_name(eid),
            "estimated_tps_low": sp["estimated_tps_low"],
            "estimated_tps_high": sp["estimated_tps_high"],
            "estimated_tps_mid": sp["estimated_tps_mid"],
            "estimated_tps_range": sp["estimated_tps_range"],
            "speed_note": sp["speed_note"],
            "vram_est_gib": p["vram_est_gib"],
            "ram_est_gib": p["ram_est_gib"],
            "n_cpu_moe": p.get("n_cpu_moe"),
            "kv_type": p.get("kv_type"),
            "offload_mode": p.get("offload_mode"),
        }
    return out


def preview_load_plan(
    model: dict[str, Any],
    cfg: CosmicConfig,
    hw: dict[str, Any],
    mode: str = "balanced",
    engine_override: str | None = None,
    context_length: int | None = None,
    kv_cache: str | None = None,
    engine_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        engine_id = pick_engine_for_model(model, mode, engine_override, cfg)
    except Exception:
        engine_id = to_public_engine_id(engine_override) or "cosmic_turbo"
    req_ctx = context_length if context_length is not None else (engine_config or {}).get("ctx_size")
    ctx, is_max_ctx = _resolve_effective_ctx(model, req_ctx, cfg.context_length or 32768)
    gpus = hw.get("gpus") or []
    gpu_name = str(gpus[0].get("name") or "") if gpus else ""
    gpu_count = len(gpus)
    free_vram_gib = sum(float(g.get("vram_free_mib") or 0.0) for g in gpus) / 1024.0
    total_vram_gib = float(hw.get("total_vram_gib") or 0.0)
    ram = hw.get("ram") or {}
    free_ram_gib = float(ram.get("available_gib") or 0.0)
    total_ram_gib = float(ram.get("total_gib") or 0.0)
    cpu_threads = int(hw.get("cpu_threads") or os.cpu_count() or 8)
    plan = plan_auto_offload(
        model=model,
        engine_id=engine_id,
        ctx=ctx,
        kv_request=kv_cache or "auto",
        total_vram_gib=total_vram_gib,
        free_vram_gib=free_vram_gib,
        free_ram_gib=free_ram_gib,
        total_ram_gib=total_ram_gib,
        cpu_threads=cpu_threads,
        engine_config=engine_config,
    )
    sp = estimate_plan_speed(model, plan, gpu_name=gpu_name, gpu_count=gpu_count, total_ram_gib=total_ram_gib)
    plan.update(sp)
    plan["is_max_context"] = is_max_ctx
    plan["native_max_context"] = int(model.get("max_context") or ctx)
    plan["context_label"] = _fmt_ctx_label(ctx)
    plan["gpu_name"] = gpu_name or "CPU"
    plan["engine_label"] = engine_display_name(engine_id)
    plan["supports_custom_config"] = engine_id in ("standard", "vllm")
    plan["mode_estimates"] = estimate_mode_speeds(model, hw, ctx)
    return plan


def _build_native_llama_cmd(
    lc_bin: str,
    model: dict[str, Any],
    engine_id: str,
    port: int,
    ctx: int,
    kv: str,
    caps: set[str],
    total_vram_gib: float = 0.0,
    free_vram_gib: float = 0.0,
    free_ram_gib: float = 0.0,
    total_ram_gib: float = 0.0,
    cpu_threads: int = 0,
    engine_config: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if os.name == "nt":
        lc_dir = os.path.dirname(os.path.abspath(lc_bin))
        cur_path = env.get("PATH", "")
        if lc_dir and lc_dir.lower() not in cur_path.lower():
            env["PATH"] = f"{lc_dir};{cur_path}" if cur_path else lc_dir
    elif platform.system().lower() == "darwin":
        lc_dir = os.path.dirname(os.path.abspath(lc_bin))
        cur_dyld = env.get("DYLD_LIBRARY_PATH", "")
        if lc_dir and lc_dir not in cur_dyld.split(":"):
            env["DYLD_LIBRARY_PATH"] = f"{lc_dir}:{cur_dyld}" if cur_dyld else lc_dir
    else:
        lc_dir = os.path.dirname(lc_bin)
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        if lc_dir and lc_dir not in cur_ld.split(":"):
            env["LD_LIBRARY_PATH"] = f"{lc_dir}:{cur_ld}" if cur_ld else lc_dir

    cfg_ov = (engine_config or {}) if engine_id == "standard" else {}
    req_ctx = cfg_ov.get("ctx_size") if cfg_ov.get("ctx_size") is not None else ctx
    effective_ctx, _is_max = _resolve_effective_ctx(model, req_ctx, 32768)

    plan = plan_auto_offload(
        model=model,
        engine_id=engine_id,
        ctx=effective_ctx,
        kv_request=kv or "auto",
        total_vram_gib=total_vram_gib,
        free_vram_gib=free_vram_gib,
        free_ram_gib=free_ram_gib,
        total_ram_gib=total_ram_gib,
        cpu_threads=cpu_threads,
        engine_config=cfg_ov,
    )

    llama_kv = plan["kv_type"]
    cmd = [
        lc_bin,
        "-m", model["path"],
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", str(plan["n_gpu_layers"]),
        "-c", str(effective_ctx),
    ]
    if "--alias" in caps and model.get("name"):
        cmd += ["--alias", str(model["name"])]
    if "--jinja" in caps:
        cmd += ["--jinja"]
    if "--reasoning-format" in caps:
        cmd += ["--reasoning-format", "deepseek"]
    if "-fa" in caps or "--flash-attn" in caps:
        cmd += ["-fa", "on"]
    has_kv = ("--cache-type-k" in caps or "-ctk" in caps) and ("--cache-type-v" in caps or "-ctv" in caps)
    if has_kv and llama_kv in ("q4_0", "q8_0", "f16", "q4_1", "q5_0", "q5_1"):
        cmd += ["-ctk", llama_kv, "-ctv", llama_kv]
    if "--parallel" in caps or "-np" in caps:
        cmd += ["-np", str(plan["parallel_slots"])]
    if "-b" in caps and "-ub" in caps:
        cmd += ["-b", str(plan["batch_size"]), "-ub", str(plan["ubatch_size"])]
    if "-t" in caps:
        cmd += ["-t", str(plan["threads"])]
    if "--threads-batch" in caps or "-tb" in caps:
        logical_cpus = int(cpu_threads or os.cpu_count() or 8)
        batch_threads = max(int(plan["threads"]), min(logical_cpus, max(4, logical_cpus - 1)))
        cmd += ["-tb", str(batch_threads)]
    if "--cache-reuse" in caps:
        cmd += ["--cache-reuse", "256"]
    if "--metrics" in caps:
        cmd += ["--metrics"]

    # Eliminate 20s+ Windows/Linux mmap page-fault stall when MoE experts are offloaded to CPU RAM
    if plan["offload_mode"] in ("moe_tiered", "moe_all_cpu", "dense_split"):
        model_sz = float(model.get("size_gib") or 0.0)
        pool_gib = float(total_vram_gib or 0.0) + float(total_ram_gib or 0.0)
        if model_sz > 0 and pool_gib >= model_sz + 3.0:
            if "--load-mode" in caps or "-lm" in caps:
                cmd += ["--load-mode", "none"]
            elif "--no-mmap" in caps:
                cmd += ["--no-mmap"]

    # Smart MoE expert offloading: NEVER mix --fit on with explicit -ncmoe / --cpu-moe!
    used_explicit_moe = False
    if plan["offload_mode"] == "moe_all_cpu":
        if "--cpu-moe" in caps or "-cmoe" in caps:
            cmd += ["--cpu-moe"]
            used_explicit_moe = True
        elif ("--n-cpu-moe" in caps or "-ncmoe" in caps) and plan.get("n_cpu_moe"):
            cmd += ["-ncmoe", str(plan["n_cpu_moe"])]
            used_explicit_moe = True
    elif plan["offload_mode"] == "moe_tiered" and plan.get("n_cpu_moe"):
        if "--n-cpu-moe" in caps or "-ncmoe" in caps:
            cmd += ["-ncmoe", str(plan["n_cpu_moe"])]
            used_explicit_moe = True
        elif "--cpu-moe" in caps or "-cmoe" in caps:
            cmd += ["--cpu-moe"]
            used_explicit_moe = True

    # Only fall back to --fit on when we have NO explicit offload plan (e.g. older llama-server binary)
    if not used_explicit_moe and plan["offload_mode"] == "full_gpu" and "--fit" in caps and "--fit-target" in caps:
        fit_margin = "512" if engine_id == "cosmic_turbo" else "1024"
        cmd += ["--fit", "on", "--fit-target", fit_margin]

    # Power-user custom extra_args (standard mode only)
    extra_raw = str(cfg_ov.get("extra_args") or "").strip()
    if extra_raw:
        try:
            cmd += shlex.split(extra_raw, posix=(os.name != "nt"))
        except Exception:
            cmd += extra_raw.split()

    profile_name = {
        "cosmic_turbo": "turbo_moe_auto",
        "cosmic_compress": "compress_moe_auto",
        "cosmic_universe": "linux_universe_offload",
    }.get(engine_id, "standard_custom" if cfg_ov else "standard")

    opts = {
        "profile": profile_name,
        "context_length": effective_ctx,
        "kv_cache": llama_kv,
        "n_gpu_layers": plan["n_gpu_layers"],
        "n_cpu_moe": plan["n_cpu_moe"],
        "parallel_slots": plan["parallel_slots"],
        "batch_size": plan["batch_size"],
        "ubatch_size": plan["ubatch_size"],
        "threads": plan["threads"],
        "vram_est_gib": plan["vram_est_gib"],
        "ram_est_gib": plan["ram_est_gib"],
        "plan_summary": plan["summary"],
        "plan_warning": plan["warning"],
    }
    return cmd, env, opts


def _guess_mlx_reasoning_parser(name: str) -> str | None:
    low = (name or "").lower()
    if "qwen3" in low or "qwq" in low:
        return "qwen3"
    if "deepseek-r1" in low or "deepseek_r1" in low:
        return "deepseek_r1"
    if "deepseek-v4" in low or "deepseek_v4" in low:
        return "deepseek_v4"
    if "glm-5" in low or "glm5" in low:
        return "glm5"
    if "glm-4" in low or "glm4" in low:
        return "glm4"
    if "gemma-4" in low or "gemma4" in low:
        return "gemma4"
    if "minimax" in low:
        return "minimax"
    return None


def _guess_mlx_tool_parser(name: str) -> str | None:
    low = (name or "").lower()
    if "qwen3" in low or "qwq" in low:
        return "qwen3"
    if "qwen" in low:
        return "qwen"
    if "deepseek" in low:
        return "hermes"
    if "llama" in low:
        return "llama"
    if "mistral" in low or "mixtral" in low:
        return "mistral"
    if "glm" in low:
        return "glm4"
    return None


def _build_apple_mlx_launch_spec(
    mlx_bin: str,
    model: dict[str, Any],
    engine_id: str,
    port: int,
    ctx: int,
    kv: str,
    mode: str,
    use_spec: bool,
    env: dict[str, str],
) -> EngineLaunchSpec:
    """Build Apple Silicon MLX Super-Engine launch spec (Continuous Batching, Radix SSD Cache, 4-bit KV, Speculative Decoding)."""
    model_path = model["path"]
    served_name = str(model.get("name") or os.path.basename(model_path))
    bname = os.path.basename(mlx_bin).lower()
    size_gib = float(model.get("size_gib") or 0.0)
    host_vram = float(model.get("host_vram_gib") or 0.0)
    is_moe = bool(model.get("is_moe"))

    mlx_env = env.copy()
    # Ensure MLX venv bin is first on PATH, disable any third-party telemetry for 100% local privacy
    mlx_dir = os.path.dirname(os.path.abspath(mlx_bin))
    mlx_env["PATH"] = f"{mlx_dir}:{mlx_env.get('PATH', '')}"
    mlx_env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    mlx_env["DO_NOT_TRACK"] = "1"
    mlx_env["RAPID_MLX_TELEMETRY"] = "0"

    if "rapid-mlx" in bname:
        cmd = [
            mlx_bin,
            "serve",
            model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--served-model-name", served_name,
            "--context-length", str(ctx),
            "--enable-prefix-cache",
            "--prefix-cache-index", "radix",
            "--pin-system-prompt",
            "--no-preflight",
            "--yes",
        ]
        tp = _guess_mlx_tool_parser(served_name)
        if tp:
            cmd += ["--enable-auto-tool-choice", "--tool-call-parser", tp]
        rp = _guess_mlx_reasoning_parser(served_name)
        if rp:
            cmd += ["--reasoning-parser", rp]
        if engine_id == "cosmic_compress" or kv in ("q4_0", "iso3", "int4", "q4"):
            cmd += ["--kv-cache-dtype", "int4"]
            kv_desc = "4-bit KV 极限压缩"
        elif kv in ("q8_0", "iso4", "int8", "q8"):
            cmd += ["--kv-cache-dtype", "int8"]
            kv_desc = "8-bit KV 均衡压缩"
        else:
            cmd += ["--kv-cache-dtype", "bf16"]
            kv_desc = "BF16 统一内存极速 KV"
        if engine_id == "vllm":
            cmd += ["--use-paged-cache"]
        disk_stream = bool(is_moe and host_vram > 0 and size_gib > host_vram * 0.95)
        if disk_stream:
            cmd += ["--disk-stream"]
        if use_spec and engine_id == "cosmic_turbo":
            cmd += ["--force-spec-decode"]
        plan_note = (
            f"Cosmic 苹果超频引擎 · Apple Silicon 统一内存 · Radix SSD 前缀缓存 · {kv_desc} · {ctx // 1024}K 上下文"
            + (" · MoE 磁盘流式越级" if disk_stream else "")
        )
        return EngineLaunchSpec(
            engine_id=engine_id,
            internal_driver="cosmic_apple_mlx",
            command=cmd,
            env=mlx_env,
            port=port,
            base_url=f"http://127.0.0.1:{port}",
            supports_anthropic_native=True,
            resolved_options={
                "mode": mode,
                "context_length": ctx,
                "kv_cache": kv_desc,
                "speculative": bool(use_spec and engine_id == "cosmic_turbo"),
                "disk_stream": disk_stream,
                "plan_summary": plan_note,
            },
        )

    if "vllm-mlx" in bname:
        cmd = [
            mlx_bin, "serve", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--continuous-batching",
        ]
        rp = _guess_mlx_reasoning_parser(served_name)
        if rp:
            cmd += ["--reasoning-parser", rp]
        return EngineLaunchSpec(
            engine_id=engine_id,
            internal_driver="cosmic_apple_mlx",
            command=cmd,
            env=mlx_env,
            port=port,
            base_url=f"http://127.0.0.1:{port}",
            supports_anthropic_native=True,
            resolved_options={
                "mode": mode,
                "context_length": ctx,
                "plan_summary": f"Cosmic 苹果超频引擎 · 连续批处理 + Paged KV · {ctx // 1024}K 上下文",
            },
        )

    # Lightweight mlx_lm.server fallback
    cmd = [
        mlx_bin,
        "--model", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    return EngineLaunchSpec(
        engine_id=engine_id,
        internal_driver="cosmic_apple_mlx",
        command=cmd,
        env=mlx_env,
        port=port,
        base_url=f"http://127.0.0.1:{port}",
        supports_anthropic_native=False,
        resolved_options={
            "mode": mode,
            "context_length": ctx,
            "plan_summary": f"Cosmic 苹果 MLX 引擎 · 统一内存原生加速 · {ctx // 1024}K 上下文",
        },
    )


def resolve_launch_spec(
    model: dict[str, Any],
    cfg: CosmicConfig,
    port: int,
    mode: str = "balanced",
    engine_override: str | None = None,
    context_length: int | None = None,
    kv_cache: str | None = None,
    speculative: bool | None = None,
    engine_config: dict[str, Any] | None = None,
) -> EngineLaunchSpec:
    engine_id = pick_engine_for_model(model, mode, engine_override, cfg)
    bins = cfg.resolved_binaries()
    cfg_ov = engine_config or {}
    req_ctx = context_length if context_length is not None else cfg_ov.get("ctx_size")
    ctx, _is_max = _resolve_effective_ctx(model, req_ctx, cfg.context_length or 32768)
    kv = (kv_cache or ("auto" if engine_id == "cosmic_turbo" else (cfg.turboquant_preset or "q4_0"))).lower()
    use_spec = cfg.speculative_enabled if speculative is None else bool(speculative)

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    model_path = model["path"]
    low = (model.get("name", "") + " " + model_path).lower()
    fmt = str(model.get("format") or "gguf").lower()

    # Apple Silicon MLX Super-Engine dispatch for MLX & Safetensors directories on macOS
    if (fmt == "mlx" or (resolve_edition() == "macos" and fmt == "safetensors")) and bins.get("cosmic_mlx"):
        return _build_apple_mlx_launch_spec(
            mlx_bin=str(bins["cosmic_mlx"]),
            model=model,
            engine_id=engine_id,
            port=port,
            ctx=ctx,
            kv=kv,
            mode=mode,
            use_spec=use_spec,
            env=env,
        )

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
            resolved_options={
                "mode": mode,
                "context_length": min(ctx, 32768),
                "numa_amx": True,
                "plan_summary": f"Linux 压缩宇宙核心 · NUMA 多线程加速 · {min(ctx, 32768) // 1024}K 上下文",
            },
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
            resolved_options={
                "mode": mode,
                "context_length": ctx,
                "speculative": use_spec and bool(model.get("has_mtp")),
                "plan_summary": f"Cosmic 极速专用核心 · 自动 MoE 热缓存 · {ctx // 1024}K 上下文",
            },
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
            kv_arg = "q4_0" if kv in ("iso3", "q4_0", "turbo2", "turboquant_iso3", "auto") else ("int8" if kv in ("iso4", "q8_0", "int8", "turboquant_iso4") else "fp16")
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
                resolved_options={
                    "mode": mode,
                    "family": family,
                    "model_arg": m_arg,
                    "context": ctx_k,
                    "context_length": ctx,
                    "kv": kv_arg,
                    "plan_summary": f"Cosmic 超级压缩核心 · {ctx_k.upper()} 上下文 · KV {kv_arg.upper()}",
                },
            )

    if engine_id == "vllm":
        vl_py = bins["vllm_python"]
        if not vl_py:
            raise RuntimeError("Cosmic 高并发引擎运行环境尚未安装，请前往「引擎与组件」页一键部署。")
        v_dtype = str(cfg_ov.get("dtype") or "float16").strip()
        v_gpu_util = float(cfg_ov.get("gpu_memory_utilization") or cfg.gpu_memory_utilization or 0.88)
        v_gpu_util = max(0.3, min(0.98, v_gpu_util))
        v_max_len = int(cfg_ov.get("max_model_len") or min(ctx, 65536))
        v_tp = max(1, int(cfg_ov.get("tensor_parallel_size") or 1))
        v_eager = True if cfg_ov.get("enforce_eager") is None else bool(cfg_ov.get("enforce_eager"))
        cmd = [
            vl_py, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--dtype", v_dtype,
            "--gpu-memory-utilization", str(round(v_gpu_util, 2)),
            "--max-model-len", str(v_max_len),
        ]
        if v_tp > 1:
            cmd += ["--tensor-parallel-size", str(v_tp)]
        if v_eager:
            cmd += ["--enforce-eager"]
        if cfg_ov.get("kv_cache_dtype") and str(cfg_ov["kv_cache_dtype"]).strip() not in ("", "auto"):
            cmd += ["--kv-cache-dtype", str(cfg_ov["kv_cache_dtype"]).strip()]
        extra_raw = str(cfg_ov.get("extra_args") or "").strip()
        if extra_raw:
            try:
                cmd += shlex.split(extra_raw, posix=(os.name != "nt"))
            except Exception:
                cmd += extra_raw.split()
        return EngineLaunchSpec(
            engine_id="vllm",
            internal_driver="vllm_core",
            command=cmd,
            env=env,
            port=port,
            base_url=f"http://127.0.0.1:{port}",
            supports_anthropic_native=False,
            resolved_options={
                "mode": mode,
                "context_length": v_max_len,
                "dtype": v_dtype,
                "gpu_memory_utilization": v_gpu_util,
                "tensor_parallel_size": v_tp,
                "enforce_eager": v_eager,
                "turboquant_preset": kv,
                "plan_summary": f"Cosmic 高并发引擎 · {v_dtype} · 显存占比 {int(v_gpu_util * 100)}% · {v_max_len // 1024}K 上下文",
            },
        )

    lc_bin = bins["llamacpp"]
    if not lc_bin:
        raise RuntimeError("Cosmic 通用推理核心尚未就绪，请前往「引擎与组件」页一键部署。")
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
        free_vram_gib=float(model.get("host_free_vram_gib") or 0.0),
        free_ram_gib=float(model.get("host_free_ram_gib") or 0.0),
        total_ram_gib=float(model.get("host_total_ram_gib") or 0.0),
        cpu_threads=int(model.get("host_cpu_threads") or 0),
        engine_config=cfg_ov,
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
