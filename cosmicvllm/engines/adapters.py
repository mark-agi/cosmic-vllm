from __future__ import annotations

import json
import math
import os
import platform
import re
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import CosmicConfig, has_multi_turboquant
from ..library import read_gguf_metadata
from ..parallel import (
    compute_heterogeneous_split,
    compute_hybrid_memory_budget,
    is_heterogeneous_gpus,
    layer_args,
    resolve_multi_gpu_plan,
    vllm_parallel,
)
from ..runtimes import (
    dedicated_ready,
    ensure_turbo_ninja,
    ensure_turbo_nvcc,
    get_install_states,
    gguf_core_ready,
    has_bundled_turbo_nvcc,
    kt_server_ready,
    preflight_strata_runtime,
    probe_kt_schema,
    probe_llama_server_caps,
    probe_vllm_caps,
    supports_parallel_switch,
    turbo_compiler_missing,
    turbo_runtime_include_dirs,
    turbo_runtime_lib_dirs,
    verify_turbo_python_headers,
)

GPU_REQUIRED_ERROR = "未检测到可用 GPU 加速环境，已阻止回退至 CPU，请先检查显卡驱动/CUDA"


class EngineActivationError(RuntimeError, ValueError):
    """Structured engine activation/selection error with explicit remediation action."""

    def __init__(
        self,
        message: str,
        *,
        remediation: str = "install_engine",
        requested_engine: str | None = None,
    ) -> None:
        super().__init__(message)
        self.remediation = remediation
        self.requested_engine = requested_engine


# 3 clean speed/compression tiers + 2 baseline reference engines + hardware plugin
ENGINE_ORDER_WIN = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard", "vllm", "cosmic_hyper"]
ENGINE_ORDER_MACOS = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"]
ENGINE_ORDER_LINUX = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard", "vllm", "cosmic_hyper"]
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
    "max_speed": "cosmic_turbo",
    "速度模式": "cosmic_turbo",
    "极速模式": "cosmic_turbo",
    "超极速模式": "cosmic_turbo",
    "cosmic_compress": "cosmic_compress",
    "strata": "cosmic_compress",
    "balanced": "cosmic_compress",
    "适中模式": "cosmic_compress",
    "中档模式": "cosmic_compress",
    "cosmic_hyper": "cosmic_hyper",
    "ninfer": "cosmic_hyper",
    "ninfer-v100": "cosmic_hyper",
    "hyper": "cosmic_hyper",
    "hyper_speed": "cosmic_hyper",
    "极致模式": "cosmic_hyper",
    "单卡极限": "cosmic_hyper",
    "单卡极限工具": "cosmic_hyper",
    "cosmic_universe": "cosmic_universe",
    "ktransformers": "cosmic_universe",
    "kt": "cosmic_universe",
    "memory_tier": "cosmic_universe",
    "压缩模式": "cosmic_universe",
    "超级压缩模式": "cosmic_universe",
    "vllm": "vllm",
    "并发模式": "vllm",
    "standard": "standard",
    "llamacpp": "standard",
    "llama.cpp": "standard",
    "兼容模式": "standard",
}

PUBLIC_ENGINE_LABELS: dict[str, str] = {
    "cosmic_turbo": "速度模式",
    "cosmic_compress": "适中模式",
    "cosmic_universe": "压缩模式",
    "cosmic_hyper": "极致模式",
    "standard": "兼容模式",
    "vllm": "并发模式",
}

CUSTOMER_ENGINE_DISPLAY_NAMES: dict[str, str] = {
    "cosmic_turbo": "Cosmic 极速引擎",
    "cosmic_compress": "Cosmic 均衡引擎",
    "cosmic_universe": "Cosmic 压缩引擎",
    "cosmic_hyper": "Cosmic 专核引擎",
    "standard": "Cosmic 原生推理核",
    "vllm": "Cosmic 并发推理核",
}

MODE_ALIAS: dict[str, str] = {
    "max_speed": "max_speed",
    "速度模式": "max_speed",
    "极速模式": "max_speed",
    "超极速模式": "max_speed",
    "cosmic_turbo": "max_speed",
    "balanced": "balanced",
    "适中模式": "balanced",
    "中档模式": "balanced",
    "cosmic_compress": "balanced",
    "memory_tier": "memory_tier",
    "压缩模式": "memory_tier",
    "超级压缩模式": "memory_tier",
    "cosmic_universe": "memory_tier",
    "hyper_speed": "hyper_speed",
    "极致模式": "hyper_speed",
    "cosmic_hyper": "hyper_speed",
}


def normalize_mode(mode: str | None) -> str:
    if not mode:
        return "balanced"
    raw = str(mode).strip()
    return MODE_ALIAS.get(raw.lower(), MODE_ALIAS.get(raw, "balanced"))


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
    return [
        {
            "id": "max_speed",
            "name": "速度模式",
            "engine_display_name": "Cosmic 极速引擎",
            "en_name": "Speed Tier",
            "target_tps": "持续生成优先",
            "tagline": "全显存最高解码速度 + 投机加速与连续批处理",
            "preferred_engines": ["cosmic_turbo", "standard", "vllm"],
            "defaults": {"context_length": 32768, "kv_cache": "auto", "speculative": True},
        },
        {
            "id": "balanced",
            "name": "适中模式",
            "engine_display_name": "Cosmic 均衡引擎",
            "en_name": "Balanced + Compress",
            "target_tps": "交互与模型规模并重",
            "tagline": "动态热专家缓存 + KV 压缩，兼顾显存与交互速度",
            "preferred_engines": ["cosmic_compress", "cosmic_turbo", "standard", "vllm"],
            "defaults": {"context_length": 65536, "kv_cache": "q4_0", "speculative": True},
        },
        {
            "id": "memory_tier",
            "name": "压缩模式",
            "engine_display_name": "Cosmic 压缩引擎",
            "en_name": "Memory Tier",
            "target_tps": "优先降低显存占用",
            "tagline": "极限显存/内存协同分层，高效承载大参数稀疏模型",
            "preferred_engines": (
                ["cosmic_universe", "cosmic_compress", "standard"]
                if ed != "macos"
                else ["cosmic_universe", "cosmic_compress", "cosmic_turbo", "standard"]
            ),
            "defaults": {"context_length": 32768, "kv_cache": "q4_0", "speculative": True},
        },
    ]


PERFORMANCE_MODES: list[dict[str, Any]] = get_performance_modes()


def to_public_engine_id(raw_id: str | None) -> str | None:
    if not raw_id:
        return None
    raw = raw_id.strip()
    return PUBLIC_ENGINE_ALIAS.get(raw.lower(), PUBLIC_ENGINE_ALIAS.get(raw, raw))


def engine_display_name(raw_id: str | None) -> str:
    pub = to_public_engine_id(raw_id) or ""
    return PUBLIC_ENGINE_LABELS.get(pub, pub or "未加载")


def customer_engine_display_name(raw_id: str | None) -> str:
    pub = to_public_engine_id(raw_id) or ""
    return CUSTOMER_ENGINE_DISPLAY_NAMES.get(pub, PUBLIC_ENGINE_LABELS.get(pub, pub or "未加载"))


@dataclass
class EngineLaunchSpec:
    engine_id: str  # cosmic_turbo | cosmic_compress | cosmic_universe | cosmic_hyper | vllm | standard
    internal_driver: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    port: int = 18080
    base_url: str = "http://127.0.0.1:18080"
    stop_command: list[str] | None = None
    supports_anthropic_native: bool = False
    resolved_options: dict[str, Any] = field(default_factory=dict)
    requested_engine: str = "auto"
    resolved_engine_id: str = ""
    accelerated: bool = True
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.resolved_engine_id:
            self.resolved_engine_id = self.engine_id


def detect_all_engines(cfg: CosmicConfig, edition: str | None = None) -> list[dict[str, Any]]:
    ed = resolve_edition(edition)
    bins = cfg.resolved_binaries()
    ft_bin = bins["freetoken"]
    st_bin = bins["strata"]
    kt_bin = bins["kt"]
    vl_py = bins["vllm_python"]
    lc_bin = bins["llamacpp"]
    mlx_bin = bins.get("cosmic_mlx")
    hyper_bin = bins.get("cosmic_hyper")

    has_cuda_gguf = gguf_core_ready(lc_bin)
    has_mac_mlx = bool(mlx_bin and os.path.isfile(mlx_bin))
    vllm_ok = has_mac_mlx if ed == "macos" else bool(vl_py and os.path.isfile(vl_py))
    tq_ok = has_mac_mlx if ed == "macos" else has_multi_turboquant(vl_py)
    install_states = get_install_states()

    if ed == "macos":
        mac_turbo_ok = has_mac_mlx
        mac_turbo_tier = "dedicated" if has_mac_mlx else "not_installed"
        return [
            {
                "id": "cosmic_turbo",
                "group": "tier",
                "name": "速度模式",
                "display_name": "Cosmic 极速引擎",
                "role": "统一内存推理",
                "description": "通过 Apple Silicon 本地推理核心生成，速度取决于模型和内存。",
                "available": mac_turbo_ok,
                "bundled": has_mac_mlx,
                "runtime_tier": mac_turbo_tier,
                "status_label": "专核就绪" if has_mac_mlx else ("基础通道" if has_cuda_gguf else "未安装"),
                "installable": not has_mac_mlx,
                "install_state": install_states.get("cosmic_turbo"),
                "binary": "Cosmic 极速引擎" if mac_turbo_ok else None,
                "version": "v4.2" if mac_turbo_ok else "待安装",
                "formats": ["mlx", "safetensors"],
                "supports_anthropic": True,
                "supports_moe_offload": True,
                "supports_speculative": True,
                "min_driver": "macOS 14+",
                "platforms": ["macOS"],
                "edition_scope": "macos",
            },
            {
                "id": "cosmic_compress",
                "group": "tier",
                "name": "适中模式",
                "display_name": "Cosmic 均衡引擎",
                "role": "交互与模型规模并重",
                "description": "兼顾高速度与 4-bit KV 省内存压缩，适合长上下文与大模型。",
                "available": mac_turbo_ok,
                "bundled": has_mac_mlx,
                "runtime_tier": mac_turbo_tier,
                "status_label": "已就绪" if mac_turbo_ok else "待部署",
                "installable": not mac_turbo_ok,
                "install_state": install_states.get("cosmic_compress"),
                "binary": "Cosmic 均衡引擎" if mac_turbo_ok else None,
                "version": "v4.2" if mac_turbo_ok else "待安装",
                "formats": ["mlx", "safetensors"],
                "supports_anthropic": True,
                "supports_moe_offload": True,
                "supports_speculative": True,
                "min_driver": "macOS 14+",
                "platforms": ["macOS"],
                "edition_scope": "macos",
            },
            {
                "id": "cosmic_universe",
                "group": "tier",
                "name": "压缩模式",
                "display_name": "Cosmic 压缩引擎",
                "role": "统一内存压缩",
                "description": "针对大参数模型的统一内存与磁盘协同分层加速。",
                "available": mac_turbo_ok,
                "bundled": has_mac_mlx,
                "runtime_tier": mac_turbo_tier,
                "status_label": "已就绪" if mac_turbo_ok else "待部署",
                "installable": not mac_turbo_ok,
                "install_state": install_states.get("cosmic_universe"),
                "binary": "Cosmic 压缩引擎" if mac_turbo_ok else None,
                "version": "v4.2" if mac_turbo_ok else "待安装",
                "formats": ["mlx", "safetensors"],
                "supports_anthropic": True,
                "supports_moe_offload": True,
                "supports_speculative": True,
                "min_driver": "macOS 14+",
                "platforms": ["macOS"],
                "edition_scope": "macos",
            },
            {
                "id": "standard",
                "group": "baseline",
                "name": "兼容模式",
                "display_name": "Cosmic 原生推理核",
                "role": "原生 GGUF 引擎 · 开放全手动参数",
                "description": "标准原生推理核，方便手动调参与速度对照。",
                "available": has_cuda_gguf,
                "bundled": has_cuda_gguf,
                "runtime_tier": "native_builtin" if has_cuda_gguf else "not_installed",
                "status_label": "已就绪" if has_cuda_gguf else "未安装",
                "installable": not has_cuda_gguf,
                "install_state": install_states.get("standard"),
                "binary": "Cosmic 原生推理核" if has_cuda_gguf else None,
                "version": "原生核" if has_cuda_gguf else "待安装",
                "formats": ["gguf"],
                "supports_anthropic": False,
                "supports_moe_offload": True,
                "supports_speculative": False,
                "min_driver": "macOS 14+",
                "platforms": ["macOS", "Windows", "Linux"],
                "edition_scope": "all",
            },
            {
                "id": "vllm",
                "group": "baseline",
                "name": "并发模式",
                "display_name": "Cosmic 并发推理核",
                "role": "Apple 核心并发档",
                "description": "使用本地 Apple 统一内存专核运行目录权重。",
                "available": vllm_ok,
                "bundled": False,
                "runtime_tier": "dedicated" if vllm_ok else "not_installed",
                "status_label": "已就绪" if vllm_ok else "未安装",
                "installable": not vllm_ok,
                "install_state": install_states.get("vllm"),
                "binary": "Cosmic 并发推理核" if vllm_ok else None,
                "version": "Apple 专核" if vllm_ok else "待安装",
                "formats": ["safetensors"],
                "supports_anthropic": False,
                "supports_moe_offload": False,
                "supports_speculative": True,
                "min_driver": "macOS 14+",
                "platforms": ["Windows", "Linux", "macOS"],
                "edition_scope": "all",
            },
        ]

    def _gguf_meta(dedicated_bin: str | None, dedicated_label: str) -> tuple[bool, str, str]:
        if dedicated_ready(dedicated_bin):
            return True, "dedicated", f"已就绪 ({dedicated_label})"
        return False, "not_installed", "未安装"

    turbo_ok, turbo_tier, turbo_status = _gguf_meta(ft_bin, "Cosmic 极速引擎")
    if turbo_compiler_missing(ft_bin):
        turbo_ok = False
        turbo_tier = "not_installed"
        turbo_status = "需安装 CUDA 编译器 nvcc"
        ft_bin = None
    comp_ok, comp_tier, comp_status = _gguf_meta(st_bin, "Cosmic 均衡引擎")
    has_kt = ed == "linux" and kt_server_ready(kt_bin)
    uni_ok, uni_tier, uni_status = _gguf_meta(kt_bin if has_kt else st_bin,
                                             "Cosmic 压缩引擎" if has_kt else "Cosmic 均衡引擎协同")
    std_ok = has_cuda_gguf
    std_tier = "native_builtin" if has_cuda_gguf else "not_installed"
    std_status = "已就绪" if has_cuda_gguf else "未安装"

    engines: list[dict[str, Any]] = [
        # --- 3 Clean Speed/Compression Modes ---
        {
            "id": "cosmic_turbo",
            "group": "tier",
            "name": "速度模式",
            "display_name": "Cosmic 极速引擎",
            "role": "优先持续生成速度",
            "description": "全显存高速解码 + 投机加速与连续批处理。",
            "available": turbo_ok,
            "bundled": turbo_ok,
            "runtime_tier": turbo_tier,
            "status_label": "仅支持已配置的本地专核" if ed == "windows" and not ft_bin else turbo_status,
            "installable": not turbo_ok and ed != "windows",
            "install_state": install_states.get("cosmic_turbo"),
            "binary": "Cosmic 极速引擎" if turbo_ok else None,
            "version": "极速引擎" if turbo_ok else "待安装",
            "formats": ["gguf", "safetensors", "gptq", "awq", "fp8"] if ft_bin else ["gguf"],
            "supports_anthropic": bool(ft_bin),
            "supports_moe_offload": True,
            "supports_speculative": True,
            "min_driver": "NVIDIA 525+",
            "platforms": ["Windows", "Linux", "macOS"],
            "edition_scope": "both",
        },
        {
            "id": "cosmic_compress",
            "group": "tier",
            "name": "适中模式",
            "display_name": "Cosmic 均衡引擎",
            "role": "交互与模型规模并重",
            "description": "兼顾高出字速度与动态热专家缓存、KV 智能压缩，轻松装下更大模型与长上下文。",
            "available": comp_ok,
            "bundled": comp_ok,
            "runtime_tier": comp_tier,
            "status_label": comp_status,
            "installable": not comp_ok,
            "install_state": install_states.get("cosmic_compress"),
            "binary": "Cosmic 均衡引擎" if comp_ok else None,
            "version": "均衡引擎" if comp_ok else "待安装",
            "formats": ["gguf"],
            "supports_anthropic": bool(st_bin),
            "supports_moe_offload": True,
            "supports_speculative": True,
            "min_driver": "NVIDIA 525+",
            "platforms": ["Windows", "Linux", "macOS"],
            "edition_scope": "both",
        },
        {
            "id": "cosmic_universe",
            "group": "tier",
            "name": "压缩模式",
            "display_name": "Cosmic 压缩引擎",
            "role": "大参数异构 MoE 极限内存协同" if has_kt else "极限显存/内存协同分层与大参数 MoE 加速",
            "description": "针对大参数稀疏模型与极限内存分层场景提供专属优化。",
            "available": uni_ok,
            "available_on_edition": True,
            "bundled": uni_ok,
            "installed_local": uni_ok,
            "runtime_tier": uni_tier,
            "status_label": uni_status,
            "installable": not has_kt if ed == "linux" else not uni_ok,
            "install_state": install_states.get("cosmic_universe"),
            "binary": "Cosmic 压缩引擎" if uni_ok else None,
            "version": "压缩引擎" if uni_ok else "待安装",
            "formats": ["gguf"],
            "supports_anthropic": False,
            "supports_moe_offload": True,
            "supports_speculative": True,
            "linux_exclusive": False,
            "min_driver": "NVIDIA 525+",
            "platforms": ["Windows", "Linux", "macOS"],
            "edition_scope": "both",
        },
        # --- 2 Reference Engines ---
        {
            "id": "standard",
            "group": "baseline",
            "name": "兼容模式",
            "display_name": "Cosmic 原生推理核",
            "role": "原生 GGUF 引擎 · 全参数开放",
            "description": "标准原生推理核，支持全部手动参数与多卡比例分层及基准对照。",
            "available": std_ok,
            "bundled": std_ok,
            "runtime_tier": std_tier,
            "status_label": std_status,
            "installable": not std_ok,
            "install_state": install_states.get("standard"),
            "binary": "Cosmic 原生推理核" if std_ok else None,
            "version": "原生核" if std_ok else "未安装",
            "formats": ["gguf"],
            "supports_anthropic": False,
            "supports_moe_offload": True,
            "supports_speculative": False,
            "min_driver": "NVIDIA 525+",
            "platforms": ["Windows", "Linux", "macOS"],
            "edition_scope": "both",
        },
        {
            "id": "vllm",
            "group": "baseline",
            "name": "并发模式",
            "display_name": "Cosmic 并发推理核",
            "role": "高并发 Safetensors 多卡并行",
            "description": "高并发吞吐与多卡 TP/PP 张量/流水线并行推理核。",
            "available": vllm_ok,
            "bundled": False,
            "runtime_tier": "dedicated" if vllm_ok else "not_installed",
            "status_label": "已就绪" if vllm_ok else "未安装",
            "installable": not vllm_ok,
            "install_state": install_states.get("vllm"),
            "binary": "Cosmic 并发推理核" if vllm_ok else None,
            "version": "并发核" if vllm_ok else "未安装",
            "formats": ["safetensors", "gptq", "awq", "fp8"],
            "supports_anthropic": False,
            "supports_moe_offload": False,
            "supports_speculative": True,
            "turboquant_ready": tq_ok,
            "min_driver": "NVIDIA 525+",
            "platforms": ["Windows", "Linux"],
            "edition_scope": "both",
        },
        # --- Hardware Plugin ---
        {
            "id": "cosmic_hyper",
            "group": "hardware_plugin",
            "name": "极致模式",
            "display_name": "Cosmic 专核引擎",
            "role": "V100 32G / RTX 5090 单卡专核",
            "description": "Linux 专属架构专调单卡超高速硬件插件。",
            "available": bool(hyper_bin and os.path.isfile(hyper_bin)) if ed == "linux" else False,
            "available_on_edition": ed == "linux",
            "bundled": False,
            "installed_local": bool(hyper_bin and os.path.isfile(hyper_bin)) if ed == "linux" else False,
            "runtime_tier": ("dedicated" if (hyper_bin and os.path.isfile(hyper_bin)) else "not_installed") if ed == "linux" else "linux_exclusive",
            "status_label": ("已就绪" if (hyper_bin and os.path.isfile(hyper_bin)) else "未安装") if ed == "linux" else "仅 Linux",
            "installable": (not bool(hyper_bin and os.path.isfile(hyper_bin))) if ed == "linux" else False,
            "install_state": install_states.get("cosmic_hyper") if ed == "linux" else None,
            "binary": ("Cosmic 专核引擎" if (hyper_bin and os.path.isfile(hyper_bin)) else None) if ed == "linux" else None,
            "version": ("已就绪" if (hyper_bin and os.path.isfile(hyper_bin)) else "待安装") if ed == "linux" else "仅 Linux",
            "formats": ["cosmic-hyper"],
            "supports_anthropic": True,
            "supports_moe_offload": True,
            "supports_speculative": True,
            "linux_exclusive": True,
            "min_driver": "R580 专有版 (V100) / 5090 开放版",
            "platforms": ["Linux"],
            "edition_scope": "linux",
        },
    ]
    return engines


def _kt_issue(model: dict[str, Any], bins: dict[str, str | None]) -> str:
    """Validate Cosmic 压缩引擎 (universe_core) prerequisites and supported MoE schemas."""
    if resolve_edition() != "linux":
        return "Cosmic 压缩引擎独立内核仅支持 Linux。"
    kt_bin = bins.get("kt")
    if not kt_server_ready(kt_bin):
        return "未检测到已就绪的 Cosmic 压缩引擎服务端，请在「引擎与硬件」中部署。"
    if _uses_volta(model):
        return "Cosmic 压缩引擎独立内核暂未提供 V100 兼容配置。"
    if model.get("format", "gguf") != "gguf":
        return "Cosmic 压缩引擎独立内核需要 GGUF 专家权重和本地模型配置。"
    path = Path(str(model.get("path") or ""))
    if path.suffix.lower() != ".gguf" or not path.is_file() or model.get("complete_shards") is False:
        return "Cosmic 压缩引擎需要完整的本地 GGUF 权重。"
    root = path.parent
    try:
        files = [p for p in root.iterdir() if p.suffix.lower() == ".gguf" and p.is_file()]
        if len(files) != int(model.get("shards") or 1):
            return "Cosmic 压缩引擎需要独立的模型目录，请检查分片或其他量化文件。"
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "Cosmic 压缩引擎需要在模型目录中提供匹配的 config.json。"
    if not isinstance(config, dict) or not config.get("model_type"):
        return "Cosmic 压缩引擎模型配置缺少 model_type。"
    if not any((root / name).is_file() for name in ("tokenizer.json", "tokenizer.model")):
        return "Cosmic 压缩引擎模型目录缺少分词器文件。"
    families: dict[str, tuple[str, ...]] = {
        "deepseek_v2": ("deepseek2",),
        "deepseek2": ("deepseek2",),
        "deepseek_v3": ("deepseek3", "deepseek2"),
        "deepseek3": ("deepseek3",),
        "qwen2_moe": ("qwen2moe",),
        "qwen2moe": ("qwen2moe",),
        "qwen3_moe": ("qwen3moe",),
        "qwen3moe": ("qwen3moe",),
        "qwen3_5_moe": ("qwen35moe",),
        "qwen35_moe": ("qwen35moe",),
        "qwen35moe": ("qwen35moe",),
        "glm4_moe": ("glm4_moe",),
        "glm4moe": ("glm4_moe",),
    }
    accepted = families.get(str(config["model_type"]).lower())
    arch = str(model.get("architecture") or "").strip().lower()
    if not accepted or arch not in accepted:
        return "Cosmic 压缩引擎未匹配当前模型架构与配置。"
    schema = probe_kt_schema(kt_bin)
    if schema and not (set(accepted) & schema):
        return "已安装的 Cosmic 压缩引擎版本未包含该模型架构支持，请更新引擎。"
    return ""


def _backend_driver(engine: str, model: dict[str, Any], bins: dict[str, str | None]) -> str:
    """Use the same family decision in load previews and in the process builder."""
    if resolve_edition() == "macos" and model.get("format") in ("mlx", "safetensors"):
        return "cosmic_apple_mlx"
    if engine == "cosmic_universe":
        return "compress_core" if _kt_issue(model, bins) else "universe_core"
    return {"cosmic_turbo": "turbo_core", "cosmic_compress": "compress_core",
            "standard": "native_cuda_core", "vllm": "vllm_core", "cosmic_hyper": "hyper_core"}[engine]


def pick_engine_for_model(model: dict[str, Any], mode: str, requested_engine: str | None, cfg: CosmicConfig,
                          bins: dict[str, str | None] | None = None,
                          installed: dict[str, dict[str, Any]] | None = None) -> str:
    mode = normalize_mode(mode)
    raw_req_str = str(requested_engine or "").strip()
    req_low = raw_req_str.lower()
    if bins is None:
        bins = cfg.resolved_binaries()
    has_mac_mlx = bool(bins.get("cosmic_mlx") and os.path.isfile(str(bins.get("cosmic_mlx"))))
    is_mac = resolve_edition() == "macos"
    fmt = str(model.get("format") or "gguf").lower()
    if installed is None:
        installed = {x["id"]: x for x in detect_all_engines(cfg)}
    states = get_install_states()

    def usable(key: str) -> bool:
        info = installed.get(key)
        return bool(info and info["available"] and ("cosmic-hyper" if fmt == "ninfer" else fmt) in info["formats"]
                    and states.get(key, {}).get("status") != "installing")

    avail = {key: usable(key) for key in PUBLIC_ENGINE_LABELS}
    if req_low and req_low != "auto":
        raw_req = raw_req_str
        alias = req_low
        key = PUBLIC_ENGINE_ALIAS.get(alias) or PUBLIC_ENGINE_ALIAS.get(raw_req)
        if not key or key not in installed:
            raise EngineActivationError("当前平台不支持所选引擎，请重新选择", remediation="install_engine", requested_engine=requested_engine)
        # Never silently launch standard or another tier when an explicit engine is requested.
        if alias in ("kt", "ktransformers"):
            issue = _kt_issue(model, bins)
            if issue:
                raise EngineActivationError(issue, remediation="install_engine" if "未检测" in issue else "check_model_format", requested_engine=requested_engine)
        if is_mac and alias in ("freetoken", "strata"):
            raise EngineActivationError("当前 Mac 使用 Apple 统一内存或原生核心，不支持指定的 CUDA 后端。", remediation="check_model_format", requested_engine=requested_engine)
        if not is_mac and alias in ("cosmic_mlx", "apple_mlx", "rapid_mlx", "vllm_mlx", "omlx"):
            raise EngineActivationError("指定的 Apple 推理核心仅支持 macOS。", remediation="check_model_format", requested_engine=requested_engine)
        if states.get(key, {}).get("status") == "installing":
            raise EngineActivationError("所选引擎仍在安装，请等待完成再加载", remediation="install_engine", requested_engine=requested_engine)
        if key == "cosmic_turbo" and bins.get("freetoken") and turbo_compiler_missing(bins.get("freetoken")):
            raise EngineActivationError("缺少 CUDA 编译工具，请检查 CUDA Toolkit 和 CUDA_HOME。", remediation="repair_cuda", requested_engine=requested_engine)
        if not installed[key]["available"]:
            raise EngineActivationError(f"{customer_engine_display_name(key)}（{PUBLIC_ENGINE_LABELS[key]}）未安装或未就绪，请在「引擎与硬件」中安装并检查状态", remediation="install_engine", requested_engine=requested_engine)
        if not avail[key]:
            rem = "select_safetensors" if key == "vllm" else "check_model_format"
            raise EngineActivationError(f"{customer_engine_display_name(key)}（{PUBLIC_ENGINE_LABELS[key]}）不支持当前模型格式 {fmt}，请切换引擎", remediation=rem, requested_engine=requested_engine)
        return key
    if fmt == "ninfer":
        if avail["cosmic_hyper"]:
            return "cosmic_hyper"
        raise EngineActivationError("请先在 Linux 部署极致模式（Cosmic 专核引擎）", remediation="install_engine", requested_engine=requested_engine)
    if fmt == "gguf":
        has_volta = _uses_volta(model)
        for tier in ("cosmic_compress", "cosmic_universe"):
            if avail[tier] and _compression_issue(tier, model, bins):
                avail[tier] = False
        if has_volta:
            vf = bins.get("volta_vf")
            if not (resolve_edition() == "linux" and cfg.volta_revive_enabled and vf and os.path.isfile(vf)):
                avail["cosmic_turbo"] = False
            if mode == "memory_tier" and avail["cosmic_universe"]:
                return "cosmic_universe"
            if avail["cosmic_compress"] and (mode != "max_speed" or not avail["cosmic_turbo"]):
                return "cosmic_compress"
            if not any(avail[t] for t in ("cosmic_compress", "cosmic_universe", "cosmic_turbo")):
                raise EngineActivationError("V100 未匹配可用专核。请在「引擎与硬件」检查 Cosmic Volta 兼容组件和模型支持范围。", remediation="install_engine", requested_engine=requested_engine)
        # Auto multi-GPU routing for non-shardable GGUF embeddings (qwen4exp / gemma4)
        cards_auto = model.get("host_cards") or []
        arch_auto = str(model.get("architecture") or "").strip().lower()
        size_auto = float(model.get("size_gib") or 0.0)
        if not is_mac and len(cards_auto) > 1 and arch_auto in ("qwen4exp", "gemma4"):
            max_single_free = max((float(c.get("vram_free_mib") or 0.0) / 1024.0 for c in cards_auto), default=0.0)
            hyb_auto = compute_hybrid_memory_budget(
                cards_auto,
                model,
                total_ram_gib=float(model.get("host_total_ram_gib") or 0.0),
                free_ram_gib=float(model.get("host_free_ram_gib") or 0.0),
                ctx=int(model.get("planning_context") or 8192),
            )
            if size_auto > 0 and max_single_free > 0 and (
                size_auto + 1.5 > max_single_free or hyb_auto["single_gpu_oom_risk"]
            ):
                if avail["cosmic_compress"]:
                    return "cosmic_compress"
                if avail["standard"]:
                    return "standard"
        # A compatibility runtime is a separate, manual choice on CUDA hosts unless no accelerated engine fits.
        if not is_mac and (model.get("host_cards") or model.get("host_gpu_available")):
            if any(avail[t] for t in ("cosmic_turbo", "cosmic_compress", "cosmic_universe")):
                avail["standard"] = False
        elif not model.get("host_cards") and not model.get("is_moe") and avail["standard"]:
            return "standard"

    low = (model.get("name", "") + " " + model.get("path", "")).lower()
    is_moe = bool(model.get("is_moe"))
    size_gib = float(model.get("size_gib") or 0.0)

    if is_mac and fmt in ("mlx", "safetensors") and has_mac_mlx:
        key = {"balanced": "cosmic_compress", "memory_tier": "cosmic_universe"}.get(mode, "cosmic_turbo")
        if not avail[key]:
            raise EngineActivationError("当前 Apple 推理核心尚未就绪，请等待安装完成。", remediation="install_engine", requested_engine=requested_engine)
        return key
    if fmt == "mlx":
        raise EngineActivationError("请先在「引擎与硬件」页一键部署「Cosmic 极速引擎」，即可直接运行该苹果生态模型权重！", remediation="install_engine", requested_engine=requested_engine)

    if fmt in ("safetensors", "gptq", "awq", "fp8"):
        if avail["cosmic_turbo"] and not _uses_volta(model):
            return "cosmic_turbo"
        if avail["vllm"]:
            return "vllm"
        if avail["cosmic_turbo"]:
            return "cosmic_turbo"
        if is_mac:
            raise EngineActivationError("请先在「引擎与硬件」页一键部署「Cosmic 极速引擎」，即可在 Apple Silicon 上直接极速运行该目录权重！", remediation="install_engine", requested_engine=requested_engine)
        raise EngineActivationError("未安装支持 Safetensors/量化目录格式的运行核心（请先在「引擎与硬件」页部署「并发模式」或「速度模式」）", remediation="install_engine", requested_engine=requested_engine)

    is_compress_flagship = bool(re.search(r"flash[-_ ]next", low)) or "deepseek-v4.1" in low or "deepseekv4.1" in low
    if mode == "memory_tier" and avail["cosmic_universe"]:
        return "cosmic_universe"

    if size_gib >= 200 and avail.get("cosmic_universe"):
        return "cosmic_universe"

    if is_compress_flagship and avail["cosmic_compress"]:
        return "cosmic_compress"

    # Align Auto with the measured single-card Qwen 3.6 offload route.
    cards = model.get("host_cards") or []
    if (fmt == "gguf" and mode in ("max_speed", "balanced") and is_moe
            and resolve_edition() == "linux" and len(cards) == 1 and avail["cosmic_compress"]
            and _match_strata_model(model) == ("qwen36", "ud-q4_k_xl", False)
            and 0 < size_gib < math.inf and cards[0].get("vram_free_mib") is not None):
        from ..quickstart import _placement

        free_ram = model.get("host_free_ram_gib")
        ctx = model.get("planning_context") or 4096
        if free_ram is not None and cards[0].get("index") is not None:
            fit = _placement(cards, {"ram": {"available_gib": free_ram}}, model, mode, ctx)
            if fit is None:
                raise ValueError("可用显存或系统内存不足，请缩短上下文或释放资源后重试。")
            if not fit["resident"]:
                return "cosmic_compress"
        elif 0 < float(cards[0]["vram_free_mib"]) < size_gib * 1024:
            return "cosmic_compress"

    if mode == "max_speed" and avail["cosmic_turbo"]:
        return "cosmic_turbo"
    if mode in ("balanced", "memory_tier") and avail["cosmic_compress"]:
        return "cosmic_compress"
    if mode == "memory_tier" and not model.get("host_cards") and avail["standard"]:
        return "standard"

    for eid in ENGINE_ORDER:
        if avail.get(eid):
            return eid
    raise EngineActivationError("尚无适配该模型的专核，请到「引擎与硬件」检查安装及模型兼容性。", remediation="install_engine", requested_engine=requested_engine)


def _configure_turbo_cuda_linker(cuda: Path, env: dict[str, str]) -> None:
    """Keep the Linux TVM JIT on the same CUDA runtime as the pip toolkit."""
    # TVM links -L$CUDA_HOME/lib64 -lcudart. A pip toolkit may ship only
    # lib/libcudart.so.13, silently letting the system's CUDA 11 win.
    match = re.fullmatch(r"cu(1[0-9])", cuda.name)
    if not match or (cuda / "lib64/libcudart.so").is_file():
        return
    runtime = cuda / "lib" / f"libcudart.so.{match[1]}"
    if not runtime.is_file():
        return
    import hashlib

    key = hashlib.sha256(os.fsencode(runtime.resolve())).hexdigest()[:16]
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    private = cache / "cosmicvllm" / f"turbo-{cuda.name}-{key}"
    libs = private / "lib"
    libs.mkdir(parents=True, exist_ok=True)
    link = libs / "libcudart.so"
    try:
        link.symlink_to(runtime.resolve())
    except FileExistsError:
        if not link.is_symlink() or link.resolve() != runtime.resolve():
            raise RuntimeError("极速专核 CUDA 运行库链接与工具包不一致，请检查缓存目录。")
    old = env.get("LIBRARY_PATH", "")
    env["LIBRARY_PATH"] = f"{libs}:{old}" if old else str(libs)
    # A previously built .so may still contain a CUDA 11 DT_NEEDED entry.
    env["TVM_FFI_CACHE_DIR"] = str(private / "tvm-ffi")


def _uses_volta(model: dict[str, Any]) -> bool:
    from ..hardware import detect_volta_gpu

    cards = model.get("host_cards")
    if cards is not None:
        return any(
            c.get("volta_revive_supported")
            or str(c.get("compute_capability") or "").strip().lower() in ("7.0", "70", "sm_70")
            or detect_volta_gpu(str(c.get("name") or ""), str(c.get("device_hex") or ""))
            for c in cards
        )
    return bool(model.get("host_has_volta_gpu")) or detect_volta_gpu(str(model.get("host_gpu_name") or ""))


def _strata_command(st_bin: str, env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """Use the same controller and Python interpreter for capability checks and launch."""
    st_path = Path(st_bin)
    st_prefix: list[str]
    st_env = dict(env)
    # Prevent 44s GitHub update-check timeout in China / offline environments
    st_env.setdefault("STRATA_UPDATE_CHECK", "0")
    if st_path.name.lower() == "strata.py":
        # A retained local controller can require an earlier engine
        # generation. Let that controller resolve its own manifest.
        components = st_path.parent.parent / "components"
        if any(p.is_file() for p in (components / "engine").glob("*/engine-component.json")):
            st_env["STRATA_COMPONENTS_DIR"] = str(components)
        bundled_py = st_path.parent / "python" / ("python.exe" if os.name == "nt" else "python3")
        venv_py = st_path.parent / "python" / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python3")
        chosen_py = bundled_py if bundled_py.is_file() else (venv_py if venv_py.is_file() else None)
        if chosen_py:
            st_prefix = [str(chosen_py), str(st_path)]
            st_env["PYTHONNOUSERSITE"] = "1"
            st_env.pop("PYTHONHOME", None)
            st_env.pop("PYTHONPATH", None)
        else:
            st_prefix = [sys.executable, str(st_path)]
    elif st_path.name.lower() == "strata.cmd" and (st_path.parent.parent / "strata.py").is_file():
        ctrl_dir = st_path.parent.parent
        bundled_py = ctrl_dir / "python" / "python.exe"
        venv_py = ctrl_dir / "python" / "Scripts" / "python.exe"
        chosen_py = bundled_py if bundled_py.is_file() else (venv_py if venv_py.is_file() else None)
        if chosen_py:
            st_prefix = [str(chosen_py), str(ctrl_dir / "strata.py")]
            st_env["PYTHONNOUSERSITE"] = "1"
            st_env.pop("PYTHONHOME", None)
            st_env.pop("PYTHONPATH", None)
        else:
            st_prefix = [st_bin]
    else:
        st_prefix = [st_bin]
    return st_prefix, st_env


def _compression_issue(engine: str, model: dict[str, Any], bins: dict[str, str | None]) -> str:
    """Check per-model requirements after the platform and installation checks."""
    if engine == "cosmic_universe" and resolve_edition() == "linux" and kt_server_ready(bins.get("kt")):
        issue = _kt_issue(model, bins)
        if not issue or not dedicated_ready(bins.get("strata")):
            return issue
    if not bins.get("strata"):
        return f"{engine_display_name(engine)}（{customer_engine_display_name(engine)}）尚未安装。"
    matched = _match_strata_model(model)
    if model.get("format", "gguf") != "gguf" or not matched:
        return f"{customer_engine_display_name(engine)}不支持该模型或量化格式。"
    if matched[0] == "qwen36" and len(model.get("host_cards") or []) > 2:
        return "当前均衡引擎运行 Qwen3.6-35B-A3B 只支持一张主卡和一张专家卡。"
    if model.get("explicit_gpu_ids") and model.get("host_cards"):
        prefix, _ = _strata_command(bins["strata"], {})
        if not supports_parallel_switch([*prefix, "launch"], "--gpu"):
            return "当前均衡引擎不支持选卡，请升级专核后重试。"
    return ""


def _launch_engine(model: dict[str, Any], cfg: CosmicConfig, mode: str, requested: str | None,
                   bins: dict[str, str | None],
                   installed: dict[str, dict[str, Any]] | None = None) -> tuple[str, str]:
    mode = normalize_mode(mode)
    req_str = str(requested or "").strip()
    req_low = req_str.lower()
    if model.get("complete_shards") is False:
        raise ValueError("模型分片不完整，请在「模型库」点「修复分片」，无需删除已有文件。")
    engine = pick_engine_for_model(model, mode, req_str or None, cfg, bins, installed)
    explicit = to_public_engine_id(req_str) if req_low and req_low != "auto" else None
    if explicit and engine != explicit:
        raise EngineActivationError(
            f"{customer_engine_display_name(explicit)}（{engine_display_name(explicit)}）无法运行此模型，请检查安装状态或选择兼容的引擎。",
            remediation="install_engine",
            requested_engine=requested,
        )
    fmt = str(model.get("format") or "gguf").lower()
    if fmt == "mlx" or (fmt == "safetensors" and resolve_edition() == "macos"):
        if not bins.get("cosmic_mlx"):
            raise EngineActivationError("请先安装 Apple Silicon 推理核心。", remediation="install_engine", requested_engine=requested)
        return engine, ""
    reason = ""
    remediation = "install_engine"
    if engine == "cosmic_turbo":
        if turbo_compiler_missing(bins.get("freetoken")):
            reason = "缺少 CUDA 编译工具，请检查 CUDA Toolkit 和 CUDA_HOME。"
            remediation = "repair_cuda"
        elif not bins.get("freetoken"):
            reason = "Cosmic 极速引擎（速度模式）尚未安装。"
            remediation = "install_engine"
        elif _uses_volta(model):
            vf = bins.get("volta_vf")
            if not (resolve_edition() == "linux" and cfg.volta_revive_enabled and vf and os.path.isfile(vf)):
                reason = "当前速度模式缺少 V100 兼容支持，请在「引擎与硬件」部署 Cosmic Volta 兼容组件。"
                remediation = "install_engine"
        if not reason and fmt == "gguf":
            cards = model.get("host_cards") or []
            arch = str(model.get("architecture") or "").strip().lower()
            if not arch and model.get("path") and os.path.isfile(str(model["path"])):
                arch = str(read_gguf_metadata(str(model["path"]), architecture_only=True).get("architecture") or "").strip().lower()
            non_shardable = arch in ("qwen4exp", "gemma4")
            if non_shardable and len(cards) > 1:
                size_gib = float(model.get("size_gib") or 0.0)
                max_single_free = max((float(c.get("vram_free_mib") or 0.0) / 1024.0 for c in cards), default=0.0)
                hyb = compute_hybrid_memory_budget(
                    cards,
                    model,
                    total_ram_gib=float(model.get("host_total_ram_gib") or 0.0),
                    free_ram_gib=float(model.get("host_free_ram_gib") or 0.0),
                    ctx=int(model.get("planning_context") or 8192),
                )
                if size_gib > 0 and max_single_free > 0 and (
                    size_gib + 1.0 > max_single_free or hyb["single_gpu_oom_risk"]
                ):
                    reason = (
                        "当前 GGUF 模型词表暂不支持跨卡张量并行，单卡加宿主机可用内存易触发显存/内存溢出；"
                        "已建议改用支持多卡显存并行的适中模式、压缩模式或原生多卡行并行。"
                    )
                    remediation = "switch_single_gpu"
            elif model.get("explicit_gpu_ids") and len(cards) > 1:
                if not supports_parallel_switch([bins["freetoken"], "serve"], "--tensor-parallel-size"):
                    reason = "当前速度模式未提供张量并行参数，请选择单卡或更新专核。"
                    remediation = "switch_single_gpu"
    elif engine in ("cosmic_compress", "cosmic_universe"):
        reason = _compression_issue(engine, model, bins)
        remediation = "install_engine" if "未安装" in reason or "未检测" in reason else "check_model_format"
    elif engine == "standard" and not explicit and fmt == "gguf":
        return engine, "当前权重或硬件未启用专用加速后端，自动选择 Cosmic 原生推理核（兼容模式）。"
    if not reason:
        return engine, ""
    if "选卡" in reason:
        raise ValueError(reason)
    raise EngineActivationError(reason, remediation=remediation, requested_engine=requested)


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


def _strata_kv(family: str, engine: str, kv: str) -> str:
    # Request a conservative format. strata-q36 / qwen4-35b-a3b manage KV internally.
    if family in ("qwen36", "qwen4-35b-a3b"):
        return "fp16"
    if engine == "cosmic_universe" or kv in ("iso3", "q4_0", "turbo2", "turboquant_iso3", "auto"):
        return "q4_0"
    return "int8" if kv in ("iso4", "q8_0", "int8", "turboquant_iso4") else "fp16"


def _qwen2_cache_guard(model: dict[str, Any], metadata: dict[str, Any] | None = None) -> bool:
    """Qwen2 K outliers can collapse to empty completions under Q4_0."""
    arch = str((metadata or {}).get("architecture") or model.get("architecture") or "").strip().lower()
    if arch:
        return arch == "qwen2"
    name = str(model.get("name") or Path(str(model.get("path") or "")).name)
    return bool(re.search(r"(?<![a-z0-9])qwen[-_. ]?2(?:[._-]5)?(?![a-z0-9])", name, re.I))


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
    is_apple_silicon: bool = False,
    allow_cpu_fallback: bool = False,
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
    if avail_vram <= 0.2 and tot_vram > 0 and "host_cards" not in model:
        avail_vram = max(0.0, tot_vram - 1.1)

    if engine_id == "cosmic_turbo":
        usable_vram = min(max(0.0, avail_vram - 0.65), tot_vram * 0.95) if tot_vram > 0 else 0.0
    elif engine_id == "cosmic_compress":
        usable_vram = min(max(0.0, avail_vram - 1.10), tot_vram * 0.89) if tot_vram > 0 else 0.0
    else:
        usable_vram = min(max(0.0, avail_vram - 0.90), tot_vram * 0.91) if tot_vram > 0 else 0.0

    # Determine KV cache precision
    kv_req_low = (kv_request or "auto").strip().lower()
    if engine_id in ("cosmic_compress", "cosmic_universe") and (family := _match_strata_model(model)):
        actual = _strata_kv(family[0], engine_id, kv_req_low)
        kv_type = {"int8": "q8_0", "fp16": "f16"}.get(actual, actual)
    elif cfg_ov.get("kv_cache_type"):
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

    # Apply before allocating KV memory so estimates and the native command agree.
    protect_qwen2 = (engine_id == "standard" and kv_type in ("q4_0", "q4", "q4_1")
                     and _qwen2_cache_guard(model, gmeta))
    if protect_qwen2:
        kv_type = "q8_0"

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

    # Keep the full precision cache on short, memory-rich turbo workloads.
    # Explicit settings and the low-memory profiles always take precedence.
    if (engine_id == "cosmic_turbo" and kv_req_low == "auto" and ctx <= 8192
            and not cfg_ov.get("kv_cache_type") and 0 < size_gib <= 3.0
            and "RTX 4070" in str(model.get("host_gpu_name", ""))):
        full_cache = _estimate_kv_gib(ctx, "f16", block_count, kv_heads, is_hybrid_ssm, parallel_slots)
        if size_gib + full_cache + compute_buf_gib + 2.5 < usable_vram:
            kv_type = "f16"
            if not cfg_ov.get("ubatch_size"):
                ubatch_size = min(batch_size, 512)
                compute_buf_gib = 1.05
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

    gpu_blocked = False
    if tot_vram <= 0.5:
        if allow_cpu_fallback:
            n_gpu_layers = 0
            offload_mode = "cpu_only"
            vram_est_gib = 0.0
            ram_est_gib = round(size_gib + kv_gib + 1.0, 2)
        else:
            n_gpu_layers = 0
            offload_mode = "gpu_unavailable"
            gpu_blocked = True
            vram_est_gib = 0.0
            ram_est_gib = round(size_gib + kv_gib + 1.0, 2)
    elif is_apple_silicon:
        # Apple Silicon uses a single unified memory pool (Metal GPU directly accesses all wired memory;
        # there is NO discrete VRAM <-> PCIe <-> CPU RAM layer split!)
        n_gpu_layers = 99
        n_cpu_moe = None
        all_cpu_moe = False
        offload_mode = "full_gpu"
        vram_est_gib = round(size_gib + kv_gib + 0.55, 2)
        ram_est_gib = 0.0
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
            min_gpu_l = 0 if allow_cpu_fallback else 1
            gpu_layers = max(min_gpu_l, min(block_count, int(vram_for_weights / max(0.05, per_layer))))
            n_gpu_layers = gpu_layers
            offload_mode = "dense_split"
            vram_est_gib = round(gpu_layers * per_layer + overhead_gib, 2)
            ram_est_gib = round(max(0.8, (block_count - gpu_layers) * per_layer + 0.8), 2)

    # A manual layer cap used to leave the preview claiming full GPU residency.
    # llama.cpp counts the output layer too. Keep the user's cap when it is
    # stricter than the memory-based plan and estimate the remaining host load.
    cap = cfg_ov.get("n_gpu_layers")
    manual_split = (cap is not None and engine_id == "standard" and not is_moe
                    and not is_apple_silicon and not gpu_blocked and tot_vram > 0.5
                    and 0 < int(cap) <= block_count and int(cap) <= n_gpu_layers)
    if manual_split:
        n_gpu_layers = int(cap)
        offload_mode = "dense_split"
        fraction = n_gpu_layers / (block_count + 1)
        vram_est_gib = round(size_gib * fraction + overhead_gib, 2)
        ram_est_gib = round(size_gib * (1 - fraction) + 0.8, 2)

    # Human-readable summary + memory pressure warning
    warning = ""
    apple_swap_pressure = False
    if gpu_blocked:
        warning = GPU_REQUIRED_ERROR
    elif is_apple_silicon:
        if tot_vram > 0 and vram_est_gib > tot_vram:
            apple_swap_pressure = True
            warning = (
                f"模型加 KV 缓存预计需 {vram_est_gib:.1f} GB，超过当前 Mac Metal 统一内存上限 ({tot_vram:.1f} GB)，"
                "将触发系统内存交换导致明显掉速，建议调小上下文或换用 4-bit 轻量模型。"
            )
        elif avail_vram > 0 and vram_est_gib > avail_vram + 0.6:
            apple_swap_pressure = True
            warning = (
                f"当前系统空闲统一内存约 {avail_vram:.1f} GB，挂载 {size_gib:.1f} GB 模型可能触发内存压缩/交换（速度约降 15%–25%），"
                "建议关闭其他占内存程序或调小上下文以获得满速。"
            )
    elif free_ram_gib > 0 and ram_est_gib > max(0.5, free_ram_gib - 0.8):
        warning = (
            f"当前系统空闲内存约 {free_ram_gib:.1f} GB，模型内存分层预计需 {ram_est_gib:.1f} GB；"
            "建议关闭占用内存的大型程序或调小上下文，避免触发硬盘虚拟内存掉速。"
        )
    elif tot_vram > 0 and avail_vram > 0 and avail_vram < tot_vram * 0.65:
        warning = (
            f"检测到本机显存正被其他应用占用（总 {tot_vram:.1f} GB / 当前空闲 {avail_vram:.1f} GB），"
            "已按空闲显存规划分层，请留意运行中的显存占用。"
        )

    if protect_qwen2 and (kv_req_low not in ("", "auto") or cfg_ov.get("kv_cache_type")):
        warning = "为避免 Qwen2 出现乱码或空回复，已改用 Q8 缓存，模型权重不变。" + warning
    if manual_split and size_gib <= vram_for_weights:
        warning = "GPU 层数受手动限制，部分计算将交给 CPU。按当前估算模型可以完整放入显存，建议恢复自动分层。" + warning

    if is_apple_silicon:
        summary = f"Apple 统一内存全量驻留 · {block_count} 层 · KV {kv_type.upper()} · {ctx // 1024}K 上下文"
    elif offload_mode == "full_gpu":
        summary = f"预计全模型驻留显存 · {block_count} 个计算层 · KV {kv_type.upper()} · {ctx // 1024}K 上下文 · {parallel_slots} 并发槽"
    elif offload_mode == "moe_tiered":
        gpu_moe = max(0, block_count - int(n_cpu_moe or 0))
        summary = (
            f"全 {block_count} 层 Attention/共享专家锁显存 · {gpu_moe} 层热专家驻留显存 + 仅 {n_cpu_moe}/{block_count} 层路由专家分层内存"
            f" · KV {kv_type.upper()} · {ctx // 1024}K 上下文"
        )
    elif offload_mode == "moe_all_cpu":
        summary = f"全 {block_count} 层 Attention/共享专家与 KV 锁显存 · 路由专家全部分层至系统内存 · KV {kv_type.upper()} · {ctx // 1024}K 上下文"
    elif offload_mode == "dense_split":
        summary = f"预计 {n_gpu_layers}/{block_count + 1} 层驻留显存（含输出层），其余使用内存 · KV {kv_type.upper()} · {ctx // 1024}K 上下文"
    elif offload_mode == "gpu_unavailable":
        summary = GPU_REQUIRED_ERROR
    else:
        summary = f"纯 CPU 内存模式 · {phys_threads} 线程 · KV {kv_type.upper()} · {ctx // 1024}K 上下文"

    return {
        "engine_id": engine_id,
        "offload_mode": offload_mode,
        "manual_layer_limit": bool(manual_split and size_gib <= vram_for_weights),
        "gpu_blocked": gpu_blocked,
        "is_moe": is_moe,
        "is_apple_silicon": is_apple_silicon,
        "apple_swap_pressure": apple_swap_pressure,
        "is_hybrid_ssm": is_hybrid_ssm,
        "block_count": block_count,
        "expert_count": expert_count,
        "expert_used_count": int(model.get("expert_used_count") or gmeta.get("expert_used_count") or 0),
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
    expert_used = int(plan.get("expert_used_count") or model.get("expert_used_count") or (8 if expert_count >= 64 else (2 if expert_count >= 2 else 0)))

    # True active weights read per generated token (GiB):
    # Attention/embeddings/lm_head (~10%) are always active; routed experts scale linearly with expert_used / expert_count.
    # Critical: NEVER artificially cap at 22%! E.g., a 2x6B MoE with 2/2 experts active reads 100% of weights every token!
    if is_moe:
        if expert_count > 1 and expert_used > 0:
            if expert_used >= expert_count:
                moe_active_frac = 1.0
            else:
                attn_frac = min(0.10, 0.025 + 0.60 / max(expert_count, 2))
                moe_active_frac = min(1.0, max(0.05, attn_frac + (1.0 - attn_frac) * (expert_used / expert_count)))
        else:
            moe_active_frac = 0.11
        active_gib = max(0.55, size_gib * moe_active_frac)
        effectively_dense = moe_active_frac >= 0.85
    else:
        active_gib = size_gib
        effectively_dense = True

    # Convert binary GiB -> decimal GB (1 GiB = 1.07374 GB) to match hardware GB/s bandwidth honestly!
    GIB_TO_GB = 1.073741824
    active_gb = active_gib * GIB_TO_GB
    kv_read_gb = max(0.02, float(plan.get("kv_gib") or 0.3) * 0.10 * GIB_TO_GB)

    tot_vram = float(plan.get("total_vram_gib") or 0.0)
    gpu_bw = estimate_gpu_bandwidth_gbs(gpu_name, max(1, gpu_count)) if tot_vram > 0.5 else 0.0
    # Dual-channel DDR5 (~46 GB/s effective MoE matvec) vs DDR4 (~32 GB/s) calibrated conservatively
    cpu_bw = 46.0 if ("50" in (gpu_name or "") or "40" in (gpu_name or "") or total_ram_gib >= 24) else 32.0
    if plan.get("engine_id") == "cosmic_universe":
        cpu_bw *= 1.32

    offload_mode = str(plan.get("offload_mode") or "full_gpu")
    g_low = (gpu_name or "").lower()
    is_apple_gpu = bool(plan.get("is_apple_silicon")) or "apple" in g_low or any(k in g_low for k in ("m1", "m2", "m3", "m4", "m5"))
    layer_scale = max(0.85, block_count / 32.0)
    if offload_mode == "full_gpu" and gpu_bw > 0:
        if is_apple_gpu:
            is_base_apple = gpu_bw <= 160.0
            active_read_gb = active_gb + (0.09 if active_gib <= 2.0 else 0.16) + kv_read_gb
            mlx_bits = int(model.get("mlx_bits") or 4)
            bit_eff = 1.0 if mlx_bits <= 4 else (0.94 if mlx_bits <= 6 else 0.90)
            if plan.get("engine_id") == "standard":
                eff_bw = gpu_bw * (0.62 if effectively_dense else 0.54)
                k_ms = (4.4 if is_base_apple else 2.8) * layer_scale
                note = f"Metal 通用兼容驻留 · {gpu_name or 'Apple Silicon'} ({int(gpu_bw)} GB/s)"
            else:
                eff_bw = gpu_bw * (0.76 if effectively_dense else 0.65) * bit_eff
                k_ms = (3.6 if is_base_apple else 2.2) * layer_scale
                note = f"苹果极速原生驻留 · {gpu_name or 'Apple Silicon'} ({int(gpu_bw)} GB/s)"
            if plan.get("apple_swap_pressure"):
                hard_overflow = tot_vram > 0 and float(plan.get("vram_est_gib") or 0.0) > tot_vram
                eff_bw *= (0.76 if hard_overflow else 0.92)
                note += " · 内存紧张"
            t_ms = (active_read_gb / max(eff_bw, 20.0)) * 1000.0 + k_ms
        elif not effectively_dense:
            t_ms = ((active_gb + 0.08 + kv_read_gb) / gpu_bw) * 1000.0 * 1.38 + 2.0 * layer_scale
            note = f"全权重驻留显存 · 跑满 {gpu_name or 'GPU'} 带宽"
        else:
            t_ms = ((active_gb + 0.08 + kv_read_gb) / gpu_bw) * 1000.0 * 1.24 + 1.5 * layer_scale
            note = f"全权重驻留显存 · 跑满 {gpu_name or 'GPU'} 带宽"
    elif offload_mode in ("moe_tiered", "moe_all_cpu") and gpu_bw > 0 and plan.get("engine_id") == "cosmic_compress" and not is_apple_gpu and tot_vram >= 8.0 and not effectively_dense:
        # Strata dynamic hot-expert LRU cache + speculative draft on NVIDIA CUDA:
        # Anchored to real RTX 3080 20G 125B MoE Q2/GSQ-RCO = 107.9 tok/s (97.4% cache hit) & Q4 ~45-55 tok/s
        free_v = max(1.0, float(plan.get("free_vram_gib") or tot_vram) - 2.5 - float(plan.get("kv_gib") or 0.8))
        cov = min(1.0, free_v / max(size_gib, 1.0))
        lru_factor = min(1.0, max(0.0, (cov - 0.04) / 0.12))
        static_hit = min(0.95, 0.12 + 0.80 * (cov ** 0.72))
        strata_hit = min(0.96, 0.74 + 0.22 * (cov ** 0.40))
        hit = static_hit + lru_factor * max(0.0, strata_hit - static_hit)
        t_raw = (active_gb * hit / max(gpu_bw * 0.66, 10.0)) * 1000.0 + (active_gb * (1.0 - hit) / cpu_bw) * 1000.0 + 5.5
        m_name = str(model.get("name") or model.get("id") or "").lower()
        is_q2 = any(k in m_name for k in ("q2_", "q2-", "iq2", "gsq-rco", "gsq_rco", "2bit"))
        draft_mult = 1.0 + lru_factor * (0.72 if is_q2 else 0.48)
        t_ms = t_raw / draft_mult
        note = f"动态热专家缓存 ({int(round(hit * 100))}% 显存命中) · 越级高吞吐加速"
    elif offload_mode == "moe_tiered" and gpu_bw > 0:
        ncmoe = int(plan.get("n_cpu_moe") or 0)
        cpu_frac = min(1.0, max(0.0, ncmoe / block_count)) * 0.85
        gpu_frac = 1.0 - cpu_frac
        t_ms = (active_gb * gpu_frac / gpu_bw) * 1000.0 * 1.45 + (active_gb * cpu_frac / cpu_bw) * 1000.0 * 1.18
        note = f"{block_count - ncmoe}/{block_count} 层专家锁显存 · 仅 {ncmoe} 层走内存"
    elif offload_mode == "moe_all_cpu" and gpu_bw > 0:
        t_ms = (active_gb * 0.16 / gpu_bw) * 1000.0 * 1.45 + (active_gb * 0.84 / cpu_bw) * 1000.0 * 1.15
        note = "全 Attention/KV 锁显存 · 路由专家全走大内存越级"
    elif offload_mode == "dense_split" and gpu_bw > 0:
        ngl = int(plan.get("n_gpu_layers") or 0)
        gpu_frac = min(1.0, max(0.0, ngl / block_count))
        cpu_frac = 1.0 - gpu_frac
        t_ms = (active_gb * gpu_frac / gpu_bw) * 1000.0 * 1.45 + (active_gb * cpu_frac / (cpu_bw * 0.82)) * 1000.0 * 1.25
        note = f"稠密分层 {ngl}/{block_count} 层在显卡 · 其余层走内存"
    else:
        t_ms = (active_gb / max(18.0, cpu_bw * 0.78)) * 1000.0 * 1.3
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

    if ed == "macos":
        order = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"]
    else:
        order = ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard", "vllm"]
    is_apple_hw = bool(hw.get("is_apple_silicon") or hw.get("unified_memory") or ed == "macos")
    out: dict[str, dict[str, Any]] = {}
    for eid in order:
        if eid == "vllm":
            v_ok = total_vram_gib > 0.5 and float(model.get("size_gib") or 0.0) <= total_vram_gib * 0.90
            base_plan = plan_auto_offload(
                model=model, engine_id="cosmic_turbo", ctx=ctx, kv_request="auto",
                total_vram_gib=total_vram_gib, free_vram_gib=free_vram_gib,
                free_ram_gib=free_ram_gib, total_ram_gib=total_ram_gib, cpu_threads=cpu_threads,
                is_apple_silicon=is_apple_hw,
            )
            sp = estimate_plan_speed(model, base_plan, gpu_name=gpu_name, gpu_count=gpu_count, total_ram_gib=total_ram_gib)
            if not v_ok:
                out[eid] = {
                    "engine_id": eid,
                    "engine_label": engine_display_name(eid),
                    "engine_display_name": customer_engine_display_name(eid),
                    "estimated_tps_range": "需 Safetensors 且装入显存",
                    "estimated_tps_mid": 0.0,
                    "speed_note": "并发模式适合 Safetensors 多卡高吞吐",
                    "vram_est_gib": base_plan["vram_est_gib"],
                    "ram_est_gib": 1.0,
                    "offload_mode": "vram_only",
                }
            else:
                out[eid] = {
                    "engine_id": eid,
                    "engine_label": engine_display_name(eid),
                    "engine_display_name": customer_engine_display_name(eid),
                    "estimated_tps_range": sp["estimated_tps_range"],
                    "estimated_tps_mid": sp["estimated_tps_mid"],
                    "speed_note": "并发模式，吞吐为估算值",
                    "vram_est_gib": base_plan["vram_est_gib"],
                    "ram_est_gib": 1.0,
                    "offload_mode": "full_gpu",
                }
            continue
        p = plan_auto_offload(
            model=model, engine_id=eid, ctx=ctx, kv_request="auto",
            total_vram_gib=total_vram_gib, free_vram_gib=free_vram_gib,
            free_ram_gib=free_ram_gib, total_ram_gib=total_ram_gib, cpu_threads=cpu_threads,
            is_apple_silicon=is_apple_hw,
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
    from ..parallel import launch_cards

    cards = launch_cards(hw)
    model = {**model, "host_cards": cards, "host_vram_gib": hw.get("total_vram_gib") or 0.0,
             "host_free_vram_gib": sum(float(g.get("vram_free_mib") or 0.0) for g in cards) / 1024.0,
             "host_gpu_name": (cards[0].get("name") or "") if cards else ""}
    model["host_has_volta_gpu"] = _uses_volta(model)
    model["host_free_ram_gib"] = (hw.get("ram") or {}).get("available_gib")
    req_ctx = context_length if context_length is not None else (engine_config or {}).get("ctx_size")
    ctx, is_max_ctx = _resolve_effective_ctx(model, req_ctx, cfg.context_length or 32768)
    model["planning_context"] = ctx
    bins = cfg.resolved_binaries()
    installed = {x["id"]: x for x in detect_all_engines(cfg)}
    error = ""
    try:
        engine_id, fallback = _launch_engine(model, cfg, mode, engine_override, bins, installed)
    except (ValueError, RuntimeError) as exc:
        error = str(exc)
        engine_id = to_public_engine_id(engine_override) or "auto"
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
        kv_request=kv_cache or ((cfg.turboquant_preset or "q4_0") if engine_id == "cosmic_compress" else "auto"),
        total_vram_gib=total_vram_gib,
        free_vram_gib=free_vram_gib,
        free_ram_gib=free_ram_gib,
        total_ram_gib=total_ram_gib,
        cpu_threads=cpu_threads,
        engine_config=engine_config,
        is_apple_silicon=bool(hw.get("is_apple_silicon") or hw.get("unified_memory") or platform.system().lower() == "darwin"),
    )
    sp = estimate_plan_speed(model, plan, gpu_name=gpu_name, gpu_count=gpu_count, total_ram_gib=total_ram_gib)
    plan.update(sp)
    mode = normalize_mode(mode)
    plan["is_max_context"] = is_max_ctx
    plan["launch_error"] = error
    plan["available"] = not error
    driver = _backend_driver(engine_id, model, bins) if not error else None
    plan["backend_driver"] = driver
    plan["internal_driver"] = driver
    plan["requested_engine"] = (engine_override or "auto").strip().lower()
    plan["resolved_engine_id"] = engine_id if not error else None
    plan["accelerated"] = bool(not error and driver != "native_cuda_core")
    plan["native_max_context"] = int(model.get("max_context") or ctx)
    plan["context_label"] = _fmt_ctx_label(ctx)
    plan["gpu_name"] = gpu_name or "CPU"
    plan["engine_label"] = engine_display_name(engine_id)
    plan["engine_display_name"] = customer_engine_display_name(engine_id)
    if not error and fallback:
        plan["summary"] = fallback + " · " + plan["summary"]
        plan["fallback_reason"] = fallback
    else:
        plan["fallback_reason"] = None
    plan["supports_custom_config"] = engine_id in ("standard", "vllm")
    # Offer the same automatic choice as the service when opening a new model.
    # A manual choice in the client always wins.
    try:
        plan["recommended_engine"], _ = _launch_engine(model, cfg, mode, "auto", bins, installed)
    except (ValueError, RuntimeError):
        plan["recommended_engine"] = None
    match = _match_strata_model(model) if plan["backend_driver"] == "compress_core" else None
    if match and match[0] in ("qwen36", "qwen4-35b-a3b"):
        plan["kv_managed_by_engine"] = True
        plan["summary"] = plan["summary"].replace("KV " + plan["kv_type"].upper(), "KV 由引擎管理")
    if plan["backend_driver"] == "turbo_core" and str(model.get("format") or "gguf").lower() == "gguf" and len(cards) > 1:
        m_arch = str(model.get("architecture") or "").strip().lower()
        if not m_arch and model.get("path") and os.path.isfile(str(model["path"])):
            m_arch = str(read_gguf_metadata(str(model["path"]), architecture_only=True).get("architecture") or "").lower()
        if m_arch in ("qwen4exp", "gemma4") and not plan.get("warning"):
            plan["warning"] = "速度模式加载当前 GGUF 权重时自动使用单卡（量化词表暂不支持跨卡张量并行）；如需多卡并行 GGUF，可切换至适中模式或压缩模式。"
    plan["mode_estimates"] = estimate_mode_speeds(model, hw, ctx)
    for tier in ("cosmic_turbo", "cosmic_compress", "cosmic_universe"):
        estimate = plan["mode_estimates"][tier]
        try:
            _launch_engine(model, cfg, mode, tier, bins, installed)
        except (ValueError, RuntimeError) as exc:
            # Do not advertise estimated speed for combinations that cannot start.
            issue = str(exc)
            estimate.clear()
            estimate.update(engine_id=tier, engine_label=engine_display_name(tier), available=False,
                            backend_driver=None, launch_error=issue, estimated_tps_range=issue,
                            estimated_tps_mid=0.0, speed_note=issue)
        else:
            estimate.update(available=True, backend_driver=_backend_driver(tier, model, bins), launch_error="")
    if len(gpus) > 1 and not bool(hw.get("is_apple_silicon")):
        split = compute_heterogeneous_split(gpus)
        hyb = compute_hybrid_memory_budget(
            gpus,
            model,
            total_ram_gib=total_ram_gib,
            free_ram_gib=free_ram_gib,
            ctx=ctx,
        )
        plan["heterogeneous_gpus"] = split["heterogeneous"]
        plan["tensor_split"] = split["tensor_split_arg"]
        plan["max_memory"] = split["max_memory"]
        plan["split_mode"] = hyb["recommended_split_mode"]
        plan["hybrid_memory_budget"] = hyb
        if split["warnings"] and not plan.get("warning"):
            plan["warning"] = split["warnings"][0]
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
    use_spec: bool = True,
    allow_cpu_fallback: bool = False,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if resolve_edition() != "macos":
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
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
        is_apple_silicon=bool(model.get("is_apple_silicon")),
        allow_cpu_fallback=allow_cpu_fallback,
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
        if "--k-cache-hadamard" in caps and llama_kv in ("q4_0", "q4_1", "q5_0", "q5_1"):
            cmd += ["--k-cache-hadamard"]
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
    # Free native MTP acceleration when the model ships MTP weights & runtime supports it
    if use_spec and model.get("has_mtp") and "--spec-type" in caps:
        cmd += ["--spec-type", "draft-mtp"]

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

    # Dynamic MoE hot-expert VRAM cache when supported (avoids PCIe stalls on offloaded MoE)
    if used_explicit_moe and "--moe-cache-mib" in caps and free_vram_gib >= 6.0:
        headroom_gib = max(0.0, free_vram_gib - float(plan.get("vram_est_gib") or 0.0) - 0.5)
        if headroom_gib < 1.0 and "-ncmoe" in cmd:
            idx_nc = cmd.index("-ncmoe") + 1
            cur_nc = int(cmd[idx_nc])
            blk = int(plan.get("block_count") or 0)
            if blk > cur_nc:
                bump = min(2, blk - cur_nc)
                cmd[idx_nc] = str(cur_nc + bump)
                headroom_gib = max(headroom_gib, 1.25)
        cache_mib = int(min(max(headroom_gib * 1024.0 * 0.75, 1024.0), 6144.0))
        if cache_mib >= 512:
            cmd += ["--moe-cache-mib", str(cache_mib)]
            if "--moe-cache-cpu-share" in caps:
                cmd += ["--moe-cache-cpu-share", "0.25"]

    # Only fall back to --fit on when we have NO explicit offload plan (e.g. older runtime binary)
    if not used_explicit_moe and plan["offload_mode"] == "full_gpu" and "--fit" in caps and "--fit-target" in caps:
        fit_margin = "512" if engine_id == "cosmic_turbo" else "1024"
        cmd += ["--fit", "on", "--fit-target", fit_margin]

    # Power-user custom extra_args (standard mode only)
    extra_raw = str(cfg_ov.get("extra_args") or "").strip()
    if extra_raw:
        try:
            extra = shlex.split(extra_raw, posix=(os.name != "nt"))
        except ValueError:
            extra = extra_raw.split()
        if _qwen2_cache_guard(model):
            for i, arg in enumerate(extra):
                flag, sep, value = arg.strip("\\\"'").partition("=")
                if flag not in ("--cache-type-k", "-ctk"):
                    continue
                value = value if sep else extra[i + 1] if i + 1 < len(extra) else ""
                if value.strip("\\\"'").lower() in ("q4_0", "q4_1", "q4"):
                    raise ValueError("Qwen2 使用 Q4 键缓存会导致乱码或空回复，请删除额外的 -ctk 参数或改用 Q8。")
        cmd += extra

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
        if engine_id in ("cosmic_compress", "cosmic_universe") or kv in ("q4_0", "iso3", "int4", "q4"):
            cmd += ["--kv-cache-dtype", "int4"]
            kv_desc = "4-bit KV 极限压缩"
        elif kv in ("q8_0", "iso4", "int8", "q8") or (host_vram > 0 and host_vram <= 20 and ctx >= 32768):
            cmd += ["--kv-cache-dtype", "int8"]
            kv_desc = "8-bit 智能省内存 KV"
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
            f"Cosmic 苹果极速引擎 · 统一内存原生通道 · {kv_desc} · {ctx // 1024}K 上下文"
            + (" · 大参数越级加速" if disk_stream else "")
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
                "plan_summary": f"Cosmic 苹果极速引擎 · 连续批处理 + Paged KV · {ctx // 1024}K 上下文",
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
            "plan_summary": f"Cosmic 苹果极速引擎 · 统一内存原生加速 · {ctx // 1024}K 上下文",
        },
    )


# Strata Control 0.1.84: setup.py FAMILIES, strata_control.models.SUPPORTED_SELECTIONS,
# q36_types.SIZES, and qwen4_family.GGUF_QUANTS / BUILDS.
_STRATA_QUANTS = {
    "qwen4-35b-a3b": (
        "ud-q4_k_xl", "ud-iq4_xs", "ud-iq3_xxs", "ud-q5_k_xl", "ud-q6_k_xl", "ud-q8_k_xl", "ud-q4_k_m",
        "gsq-rco-iq2_s", "gsq-rco-q2_k_xl", "gsq-rco-iq3_xxs", "gsq-rco-iq3_s",
        "gsq-rco-iq3_xxs-abliterated", "gsq-rco-iq2_s-abliterated",
        "ukisai-gsq-rco-iq2_s", "ukisai-gsq-rco-q2_k_xl", "ukisai-gsq-rco-iq3_xxs", "ukisai-gsq-rco-iq3_s",
        "gsq-rco-q3_k_xxs", "gsq-rco-q3_k", "gsq-rco-q3_k_xl", "gsq-rco-q4_k_s",
        "compact", "balanced", "ultra",
    ),
    "qwen36": ("ud-q4_k_xl", "ud-q6_k_xl", "q8_0"),
    "qwen": ("q2_0", "iq2_xs", "iq3_xxs", "iq3_s"),
    "swift": ("iq2_xs", "iq3_xxs", "iq3_s"),
    "coder": ("iq1_m",),
    "gyro": ("gyro-s", "gyro-m"),
    "unsloth": ("ud-iq1_m", "ud-q2_0", "ud-iq2_xs", "ud-q2_k_xl", "ud-iq3_xxs",
                "ud-q3_k_xl", "ud-iq4_xs", "ud-iq4_xs-v31", "ud-q4_k_xl", "ud-q5_k_xl",
                "ud-q6_k_xl", "q8_0"),
}


def _match_strata_model(model: dict[str, Any]) -> tuple[str, str, bool] | None:
    """Match GGUF metadata first. Leave unsupported architectures to a native engine."""
    arch = str(model.get("architecture") or "").strip().lower()
    if arch and arch not in ("qwen35moe", "qwen4exp"):
        return None
    low = f"{model.get('name', '')} {model.get('repo_id', '')} {model.get('path', '')}".lower()
    if re.search(r"qwen4[-_ ]35b", low) or (arch == "qwen4exp" and "35b" in low):
        if (arch and arch != "qwen4exp") or _uses_volta(model):
            return None
        family = "qwen4-35b-a3b"
    elif re.search(r"qwen3[.]6[-_ ]35b", low) or (arch == "qwen35moe" and "35b-a3b" in low):
        if arch and arch != "qwen35moe":
            return None
        family = "qwen36"
    elif re.search(r"flash[-_ ]next", low) and arch != "qwen35moe":
        if "gyro" in low:
            family = "gyro"
        elif "coder" in low:
            family = "coder"
        elif "swift" in low:
            family = "swift"
        elif "unsloth" in low or "ud-" in low or "q8_0" in low:
            family = "unsloth"
        else:
            family = "qwen"
    else:
        return None

    # Prefer the complete filename (including UD- / GSQ-RCO-) over abbreviated library labels.
    candidates = _STRATA_QUANTS[family]
    blob = f"{Path(str(model.get('path') or '')).name} {model.get('name', '')} {model.get('quant', '')}".lower()
    for tag in sorted(candidates, key=len, reverse=True):
        if re.search(r"(?<![a-z0-9])" + re.escape(tag) + r"(?![a-z0-9_])", blob):
            return family, tag, False
    return None


def _volta_vllm_args(command: list[str], enforce_eager: bool) -> list[str]:
    """Normalize both --flag=value and --flag value, including extra arguments."""
    safe: list[str] = []
    args = iter(command)
    for token in args:
        key, sep, value = token.partition("=")
        key = key.replace("_", "-")
        if key in ("--dtype", "--attention-backend", "--kv-cache-dtype", "--quantization", "-q",
                   "--attention-config", "--attention-config.backend"):
            if not sep:
                value = next(args, "")
            if not value or value.startswith("-"):
                raise ValueError(f"缺少 {key} 的参数值。")
            if key in ("--quantization", "-q") and not any(
                bad in value.lower() for bad in ("marlin", "fp8")
            ):
                safe.extend([key, value])
            if key == "--attention-config":
                try:
                    config = json.loads(value)
                except ValueError as exc:
                    raise ValueError("请使用有效的注意力配置 JSON。") from exc
                if not isinstance(config, dict):
                    raise ValueError("请使用有效的注意力配置 JSON。")
                config.pop("backend", None)
                if config:
                    safe.extend([key, json.dumps(config)])
        elif key not in ("--enforce-eager", "--no-enforce-eager"):
            safe.append(token)
    safe.extend(["--dtype", "float16"])
    if enforce_eager:
        safe.append("--enforce-eager")
    return safe


def _maybe_wrap_volta_vf(
    spec: EngineLaunchSpec,
    cfg: CosmicConfig,
    bins: dict[str, str | None],
    model: dict[str, Any],
) -> EngineLaunchSpec:
    """Apply Tesla V100 / Volta (sm_70) acceleration & stability guards on BOTH Linux and Windows."""
    # Apply user-switched CUDA Toolkit path if configured
    pref_cuda = str(getattr(cfg, "preferred_cuda_path", "") or "").strip()
    if pref_cuda and os.path.isdir(pref_cuda):
        spec.env = dict(spec.env)
        spec.env["CUDA_HOME"] = pref_cuda
        spec.env["CUDA_PATH"] = pref_cuda
        bin_p = os.path.join(pref_cuda, "bin")
        if os.path.isdir(bin_p):
            sep = ";" if os.name == "nt" else ":"
            spec.env["PATH"] = f"{bin_p}{sep}{spec.env.get('PATH', '')}"

    if spec.engine_id in ("cosmic_hyper",):
        return spec
    cards = model.get("host_cards") or []
    if not _uses_volta(model):
        return spec

    ed = resolve_edition()
    spec.env = dict(spec.env)
    spec.env.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
    spec.env.setdefault("CUDA_MODULE_LOADING", "LAZY")
    spec.resolved_options = dict(spec.resolved_options)

    def _apply_volta_engine_tuning() -> None:
        if spec.internal_driver == "compress_core":
            spec.env["STRATA_I8_SM70"] = "0"
            spec.env["STRATA_Q36_BLAS_F32"] = "1"
            spec.env.setdefault("STRATA_WATCHDOG_S", "900")
            spec.env.setdefault("STRATA_ENGINE_BACKEND", "cuda")
            if spec.resolved_options.get("family") == "qwen36" and "STRATA_Q36_BLAS_F32=1" not in spec.command:
                spec.command = [*spec.command, "--set", "STRATA_Q36_BLAS_F32=1"]
        elif spec.internal_driver == "turbo_core":
            spec.env.setdefault("PTXAS_OPTIONS", "--override-directive-values --maxrregcount=192")
            if "--dtype" not in spec.command:
                spec.command = [*spec.command, "--dtype", "float16"]
            if "--attention-backend" not in spec.command:
                spec.command = [*spec.command, "--attention-backend", "triton"]
        elif spec.internal_driver == "vllm_core":
            eager = True if spec.resolved_options.get("enforce_eager_explicit") is None else bool(
                cfg.v100_enforce_eager or spec.resolved_options.get("enforce_eager")
            )
            spec.command = _volta_vllm_args(spec.command, eager)
            spec.resolved_options.update(enforce_eager=eager, kv_cache_dtype="auto", turboquant_preset="auto")
            spec.env["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
            spec.env["VLLM_USE_TRITON_FLASH_ATTN"] = "0"
            spec.env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
            # Prevent multi-V100 PCIe / mixed-GPU NCCL P2P hang on dual V100 servers
            if len(cards) > 1:
                all_sxm = all("sxm" in str(c.get("name") or "").lower() for c in cards)
                if not all_sxm or is_heterogeneous_gpus(cards):
                    spec.env.setdefault("NCCL_P2P_DISABLE", "1")
                    spec.env.setdefault("NCCL_IB_DISABLE", "1")
            spec.resolved_options["dtype"] = "float16"
            spec.resolved_options["volta_safe_attention"] = "XFORMERS"

    # Windows native V100 path: no LD_PRELOAD proxy exists on Win32, so apply native CUDA 12 sm_70 tuning directly
    if ed == "windows":
        _apply_volta_engine_tuning()
        spec.resolved_options["volta_windows_opt_active"] = True
        spec.resolved_options["volta_preferred_cuda"] = "cuda12"
        summary = str(spec.resolved_options.get("plan_summary") or "")
        if "Volta" not in summary:
            spec.resolved_options["plan_summary"] = (
                f"{summary} · Windows V100 (sm_70) FP16 稳定优化已启用"
                if summary else "Windows V100 (sm_70) FP16 稳定优化已启用"
            )
        return spec

    if ed != "linux" or not getattr(cfg, "volta_revive_enabled", True):
        _apply_volta_engine_tuning()
        return spec
    vf_bin = bins.get("volta_vf")
    if not vf_bin or not os.path.isfile(vf_bin):
        # Even without vf installed on Linux, still apply safe sm_70 runtime flags
        _apply_volta_engine_tuning()
        spec.resolved_options["volta_linux_opt_active"] = True
        return spec
    if not spec.command or spec.command[0] == vf_bin:
        return spec
    spec.command = [vf_bin, *spec.command]
    spec.env.setdefault("VF_TRITON_TC", "1")
    _apply_volta_engine_tuning()
    spec.resolved_options["volta_revive_active"] = True
    summary = str(spec.resolved_options.get("plan_summary") or "")
    if "Volta" not in summary:
        spec.resolved_options["plan_summary"] = f"{summary} · V100 Volta 稳定优化已启用" if summary else "V100 Volta 稳定优化已启用"
    return spec


def _finalize_launch_spec(
    spec: EngineLaunchSpec,
    requested_engine: str | None,
    fallback_reason: str | None,
) -> EngineLaunchSpec:
    req = (requested_engine or "auto").strip().lower()
    accelerated = spec.internal_driver != "native_cuda_core"
    spec.requested_engine = req
    spec.resolved_engine_id = spec.engine_id
    spec.accelerated = accelerated
    spec.fallback_reason = fallback_reason or None
    spec.resolved_options = {
        **spec.resolved_options,
        "requested_engine": req,
        "resolved_engine_id": spec.engine_id,
        "accelerated": accelerated,
        "internal_driver": spec.internal_driver,
        "fallback_reason": fallback_reason or None,
        "engine_display_name": customer_engine_display_name(spec.engine_id),
    }
    return spec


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
    allow_cpu_fallback: bool = False,
) -> EngineLaunchSpec:
    mode = normalize_mode(mode)
    engine_override = str(engine_override or "").strip() or None
    if engine_override and engine_override.lower() == "auto":
        engine_override = "auto"
    bins = cfg.resolved_binaries()
    cfg_ov = engine_config or {}
    req_ctx = context_length if context_length is not None else cfg_ov.get("ctx_size")
    ctx, _is_max = _resolve_effective_ctx(model, req_ctx, cfg.context_length or 32768)
    engine_id, fallback_reason = _launch_engine({**model, "planning_context": ctx}, cfg, mode, engine_override, bins)
    allow_cpu = bool(allow_cpu_fallback or cfg_ov.get("allow_cpu_fallback"))
    is_mac_ed = resolve_edition() == "macos" or bool(model.get("is_apple_silicon"))

    # Strict GPU-Only Enforcement: NEVER silently fall back to CPU when GPU inference is selected
    has_hw_info = ("host_cards" in model or "host_vram_gib" in model or "host_gpu_available" in model)
    if not is_mac_ed and not allow_cpu and has_hw_info:
        cards_check = model.get("host_cards") or []
        vram_check = float(model.get("host_vram_gib") or 0.0)
        if model.get("host_gpu_available") is False or (not cards_check and vram_check <= 0.5):
            raise RuntimeError(GPU_REQUIRED_ERROR)

    if model.get("explicit_gpu_ids") and len(model.get("host_cards") or []) > 1 and engine_id not in ("vllm", "standard", "cosmic_turbo", "cosmic_compress", "cosmic_universe"):
        raise ValueError("极致模式（Cosmic 专核引擎）仅支持单卡运行，多卡请选择速度模式/适中模式/压缩模式或并发/兼容模式。")
    kv = (kv_cache or ("auto" if engine_id == "cosmic_turbo" else (cfg.turboquant_preset or "q4_0"))).lower()
    use_spec = cfg.speculative_enabled if speculative is None else bool(speculative)

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if not is_mac_ed:
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    model_path = model["path"]
    low = (model.get("name", "") + " " + model_path).lower()
    fmt = str(model.get("format") or "gguf").lower()

    # Apple Silicon Super-Engine dispatch for MLX & Safetensors directories on macOS
    if (fmt == "mlx" or (resolve_edition() == "macos" and fmt == "safetensors")) and bins.get("cosmic_mlx"):
        return _finalize_launch_spec(
            _build_apple_mlx_launch_spec(
                mlx_bin=str(bins["cosmic_mlx"]),
                model=model,
                engine_id=engine_id,
                port=port,
                ctx=ctx,
                kv=kv,
                mode=mode,
                use_spec=use_spec,
                env=env,
            ),
            engine_override,
            fallback_reason,
        )

    # Cosmic Hyper Core (single-GPU ultra C++/CUDA engine for V100 32G & RTX 5090 .ninfer checkpoints)
    if engine_id == "cosmic_hyper" and bins.get("cosmic_hyper"):
        hyper_bin = str(bins["cosmic_hyper"])
        hyper_env = env.copy()
        lib_dir = str(Path(hyper_bin).resolve().parent.parent / "lib")
        if os.path.isdir(lib_dir):
            cur_ld = hyper_env.get("LD_LIBRARY_PATH", "")
            hyper_env["LD_LIBRARY_PATH"] = f"{lib_dir}:{cur_ld}" if cur_ld else lib_dir
        if _uses_volta(model):
            hyper_env.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
            hyper_env.setdefault("CUDA_MODULE_LOADING", "LAZY")
        cmd = [
            hyper_bin,
            "--model", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if use_spec:
            spec_algo = "dflash2" if "dflash" in low else "mtp"
            cmd += ["--spec", spec_algo]
        return _finalize_launch_spec(
            EngineLaunchSpec(
                engine_id="cosmic_hyper",
                internal_driver="hyper_core",
                command=cmd,
                env=hyper_env,
                port=port,
                base_url=f"http://127.0.0.1:{port}",
                supports_anthropic_native=True,
                resolved_options={
                    "mode": mode,
                    "context_length": ctx,
                    "speculative": use_spec,
                    "nvfp4_enabled": "nvfp4" in low,
                    "volta_sm70_tuned": _uses_volta(model),
                    "plan_summary": f"极致模式 · Cosmic 专核引擎 · CUDA Graph + 投机加速 · {ctx // 1024}K 上下文",
                },
            ),
            engine_override,
            fallback_reason,
        )

    if engine_id == "cosmic_universe" and _backend_driver(engine_id, model, bins) == "universe_core":
        kt_bin = bins["kt"]
        gguf_dir = str(Path(model_path).parent)
        kt_cards = model.get("host_cards") or []
        kt_split = compute_heterogeneous_split(kt_cards) if len(kt_cards) > 1 else None
        kt_budget = compute_hybrid_memory_budget(
            kt_cards,
            model,
            total_ram_gib=float(model.get("host_total_ram_gib") or 0.0),
            free_ram_gib=float(model.get("host_free_ram_gib") or 0.0),
            ctx=min(ctx, 32768),
        )
        kt_env = env.copy()
        if kt_split and kt_split.get("cuda_visible_devices"):
            kt_env.setdefault("CUDA_VISIBLE_DEVICES", kt_split["cuda_visible_devices"])
        if kt_split and kt_split.get("max_memory"):
            kt_env["COSMIC_GPU_MAX_MEMORY"] = json.dumps(kt_split["max_memory"], separators=(",", ":"))
        logical_cpus = int(model.get("host_cpu_threads") or os.cpu_count() or 8)
        cpu_infer_threads = max(4, min(32, logical_cpus - 2 if logical_cpus >= 8 else logical_cpus))
        safe_cache_lens = min(ctx, 8192) if kt_budget["host_ram_tight"] else min(ctx, 32768)
        cmd = [
            kt_bin,
            "--model_path", gguf_dir,
            "--gguf_path", gguf_dir,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--cpu_infer", str(cpu_infer_threads),
            "--max_new_tokens", "4096",
            "--cache_lens", str(safe_cache_lens),
            "--use_cuda_graph", "true",
        ]
        gpu_tag = f"{len(kt_cards)} 卡" if len(kt_cards) > 1 else "单卡"
        return _finalize_launch_spec(
            _maybe_wrap_volta_vf(
                EngineLaunchSpec(
                    engine_id="cosmic_universe",
                    internal_driver="universe_core",
                    command=cmd,
                    env=kt_env,
                    port=port,
                    base_url=f"http://127.0.0.1:{port}",
                    supports_anthropic_native=False,
                    resolved_options={
                        "mode": mode,
                        "context_length": safe_cache_lens,
                        "cpu_infer": cpu_infer_threads,
                        "heterogeneous_gpus": bool(kt_split and kt_split["heterogeneous"]),
                        "max_memory": kt_split["max_memory"] if kt_split else {},
                        "hybrid_memory_budget": kt_budget,
                        "numa_amx": None,
                        "plan_summary": f"压缩模式 · Cosmic 压缩引擎 · {gpu_tag}显存与内存协同 ({cpu_infer_threads} 线程) · {safe_cache_lens // 1024}K 上下文",
                    },
                ),
                cfg, bins, model,
            ),
            engine_override,
            fallback_reason,
        )

    cards = model.get("host_cards") or []
    pinned = bool(model.get("explicit_gpu_ids"))
    split_info = compute_heterogeneous_split(cards) if len(cards) > 1 else None
    if split_info and split_info.get("max_memory"):
        env["COSMIC_GPU_MAX_MEMORY"] = json.dumps(split_info["max_memory"], separators=(",", ":"))
    if engine_id == "cosmic_turbo" and bins.get("freetoken"):
        ft_bin = bins["freetoken"]
        ft_env = env.copy()
        ensure_turbo_ninja(ft_bin, from_install=False)
        ft_bin_dirs: list[str] = []
        for p_dir in (str(Path(ft_bin).parent), str(Path(ft_bin).resolve().parent)):
            if p_dir and p_dir not in ft_bin_dirs:
                ft_bin_dirs.append(p_dir)
        cur_path = ft_env.get("PATH", "")
        cur_parts = [x for x in cur_path.split(os.pathsep) if x]
        missing_dirs = [d for d in ft_bin_dirs if d not in cur_parts]
        if missing_dirs:
            ft_env["PATH"] = os.pathsep.join(missing_dirs + cur_parts)
        if os.name != "nt":
            if not has_bundled_turbo_nvcc(ft_bin):
                ensure_turbo_nvcc(ft_bin, from_install=False)
            venv_root = Path(ft_bin).resolve().parent.parent
            for cand in sorted(venv_root.glob("lib/python*/site-packages/nvidia/cu1*"), reverse=True):
                if (cand / "bin" / "nvcc").is_file():
                    _configure_turbo_cuda_linker(cand, ft_env)
                    ft_env["CUDA_HOME"] = str(cand)
                    ft_env["CUDA_PATH"] = str(cand)
                    ft_env["PATH"] = f"{cand / 'bin'}:{ft_env.get('PATH', '')}"
                    ft_env.setdefault("FREETOKEN_ALLOW_CUDA_MISMATCH", "1")
                    break
            # Prepend all venv nvidia/*/lib directories in LD_LIBRARY_PATH (cu1*, cublas, nccl, cudnn, etc.)
            nv_libs = turbo_runtime_lib_dirs(ft_bin)
            if nv_libs:
                cur_ld = ft_env.get("LD_LIBRARY_PATH", "")
                joined_libs = ":".join(nv_libs)
                ft_env["LD_LIBRARY_PATH"] = f"{joined_libs}:{cur_ld}" if cur_ld else joined_libs
            # Shadow stale host /usr/include CUDA headers (e.g. CUDA 11.5 cuda_texture_types.h) with bundled cu13 headers
            nv_incs = turbo_runtime_include_dirs(ft_bin)
            if nv_incs:
                prepend_flags = " ".join(f"-I{inc}" for inc in nv_incs)
                cur_nvcc_flags = ft_env.get("NVCC_PREPEND_FLAGS", "").strip()
                ft_env["NVCC_PREPEND_FLAGS"] = f"{prepend_flags} {cur_nvcc_flags}".strip() if cur_nvcc_flags else prepend_flags
                for inc_str in reversed(nv_incs):
                    for env_k in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
                        cur_v = ft_env.get(env_k, "")
                        if inc_str not in cur_v.split(":"):
                            ft_env[env_k] = f"{inc_str}:{cur_v}" if cur_v else inc_str
            # Verify Python.h and pyconfig.h for Triton/TVM JIT compilation
            _hdr_ok, inc_dirs = verify_turbo_python_headers(ft_bin)
            for inc_str in reversed(inc_dirs):
                for env_k in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
                    cur_v = ft_env.get(env_k, "")
                    if inc_str not in cur_v.split(":"):
                        ft_env[env_k] = f"{inc_str}:{cur_v}" if cur_v else inc_str
        served_name = str(model.get("name") or os.path.basename(model_path))
        cmd = [
            ft_bin, "serve",
            "--model-path", model_path,
            "--served-model-name", served_name,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--enable-timings-report",
        ]
        gguf_tp_note = ""
        model_arch = str(model.get("architecture") or "").strip().lower()
        if fmt == "gguf" and not model_arch and model_path and os.path.isfile(model_path):
            model_arch = str(read_gguf_metadata(model_path, architecture_only=True).get("architecture") or "").strip().lower()
        explicit_gpu_count = len([x for x in str(model.get("explicit_gpu_ids") or "").split(",") if x.strip()])
        requested_multi_gpu = len(cards) > 1 or explicit_gpu_count > 1
        mgpu_plan = resolve_multi_gpu_plan("cosmic_turbo", cards, {**model, "architecture": model_arch}, cfg_ov)
        if fmt == "gguf" and model_arch in ("qwen4exp", "gemma4") and requested_multi_gpu:
            # GGML quantized embedding tables (Qwen4 / Gemma4) are not sharded over TP.
            # Keep TP=1 cleanly on the primary selected GPU instead of crashing.
            ft_tp = 1
            gguf_tp_note = "速度模式加载当前 GGUF 权重时自动使用单卡（量化词表暂不支持跨卡张量并行）；如需多卡并行 GGUF，可切换至适中模式或压缩模式。"
            if cards:
                best_card = max(cards, key=lambda c: float(c.get("vram_free_mib") or 0.0))
                best_id = str(best_card.get("gpu_uuid") or best_card.get("index") or "0")
                ft_env["CUDA_VISIBLE_DEVICES"] = best_id
        else:
            ft_tp = int(mgpu_plan["tensor_parallel_size"])
        if ft_tp > 1:
            cmd += ["--tensor-parallel-size", str(ft_tp)]
        # Opt-in, measured 4K dense GGUF profile only. Keep old CLI defaults.
        single_user = False
        if (cfg_ov.get("single_user") is True and len(cards) == 1 and fmt == "gguf"
                and model.get("is_moe") is False and not model.get("expert_count")
                and not (use_spec and model.get("has_mtp")) and ctx == 4096
                and resolve_edition() == "linux" and not _uses_volta(model)):
            profile = {
                "--cuda-graph-max-bs": "1", "--max-seq-len-override": "4096",
                "--max-running-requests": "1", "--memory-ratio": "0.75", "--num-tokens": "8192",
            }
            if all(supports_parallel_switch([ft_bin, "serve"], flag) for flag in profile):
                for flag, value in profile.items():
                    cmd.extend([flag, value])
                single_user = True
        prefill_d2d = False
        turbo_budget = mgpu_plan.get("hybrid_budget") or compute_hybrid_memory_budget(
            cards,
            model,
            total_ram_gib=float(model.get("host_total_ram_gib") or 0.0),
            free_ram_gib=float(model.get("host_free_ram_gib") or 0.0),
            ctx=ctx,
        )
        if model.get("is_moe"):
            # Guard against host OOM Killer on tight-RAM servers (e.g. 31 GiB RAM):
            # only enable automatic host-RAM MoE expert caching when host RAM can safely hold offloaded experts.
            if turbo_budget["host_ram_tight"]:
                cmd += ["--moe-strategy", "auto", "--kv-reserve-tokens", str(min(ctx, 8192))]
                if supports_parallel_switch([ft_bin, "serve"], "--memory-ratio") and "--memory-ratio" not in cmd:
                    cmd += ["--memory-ratio", "0.90"]
            else:
                cmd += ["--moe-strategy", "auto", "--moe-cache-auto", "--kv-reserve-tokens", str(min(ctx, 32768))]
            if (cfg_ov.get("moe_prefill_hit_d2d") is True and mode == "max_speed"
                    and model.get("architecture") == "qwen35moe" and fmt == "gguf"
                    and len(cards) == 1 and not _uses_volta(model) and resolve_edition() == "linux"
                    and supports_parallel_switch([ft_bin, "serve"], "--moe-prefill-hit-d2d")):
                cmd.append("--moe-prefill-hit-d2d")
                prefill_d2d = True
            if mode == "memory_tier" and not turbo_budget["host_ram_tight"]:
                cmd += ["--embed-weights", "host"]
        if use_spec and model.get("has_mtp"):
            cmd += ["--spec-algo", "mtp"]
        return _finalize_launch_spec(
            _maybe_wrap_volta_vf(
                EngineLaunchSpec(
                    engine_id="cosmic_turbo",
                    internal_driver="turbo_core",
                    command=cmd,
                    env=ft_env,
                    port=port,
                    base_url=f"http://127.0.0.1:{port}",
                    supports_anthropic_native=True,
                    resolved_options={
                        "mode": mode,
                        "context_length": ctx,
                        "speculative": use_spec and bool(model.get("has_mtp")),
                        "tensor_parallel_size": ft_tp,
                        "heterogeneous_gpus": bool(split_info and split_info["heterogeneous"]),
                        "max_memory": split_info["max_memory"] if split_info else {},
                        **({"single_user": True, "kv_capacity_tokens": 8192} if single_user else {}),
                        **({"moe_prefill_hit_d2d_requested": True} if prefill_d2d else {}),
                        **({"plan_warning": gguf_tp_note} if gguf_tp_note else {}),
                        "plan_summary": ("单用户 · " if single_user else "") + f"TP {ft_tp} · {ctx // 1024}K 上下文" +
                                        (" · MTP 已请求" if use_spec and model.get("has_mtp") else ""),
                    },
                ),
                cfg, bins, model,
            ),
            engine_override,
            fallback_reason,
        )

    if (engine_override or "").strip().lower() in ("kt", "ktransformers"):
        raise EngineActivationError("所选 Cosmic 压缩引擎服务端或权重已不可用，请重新检查。", remediation="install_engine", requested_engine=engine_override)
    if engine_id in ("cosmic_compress", "cosmic_universe") and bins.get("strata"):
        st_bin = bins["strata"]
        matched = _match_strata_model(model)
        if matched is not None:
            ok_pf, err_pf = preflight_strata_runtime(st_bin, model, timeout_s=8.0)
            if not ok_pf:
                raise EngineActivationError(err_pf, remediation="install_engine", requested_engine=engine_override)
            family, m_arg, _is_custom = matched
            st_prefix, st_env = _strata_command(st_bin, env)

            # Pass the exact shard-1 GGUF file for qwen4-35b-a3b (or folders containing sibling sidecar/draft GGUFs)
            parent_dir = os.path.dirname(model_path)
            has_sibling_gguf = False
            if int(model.get("shards") or 1) > 1 and os.path.isdir(parent_dir):
                base_stem = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", os.path.basename(model_path), flags=re.I).lower()
                try:
                    has_sibling_gguf = any(
                        f.lower().endswith(".gguf") and not f.lower().startswith(base_stem)
                        for f in os.listdir(parent_dir)
                    )
                except OSError:
                    has_sibling_gguf = False
            target_path = (
                model_path
                if (family == "qwen4-35b-a3b" or has_sibling_gguf or int(model.get("shards") or 1) <= 1)
                else parent_dir
            )
            ctx_k = f"{ctx // 1024}k" if ctx % 1024 == 0 else str(ctx)
            kv_arg = _strata_kv(family, engine_id, kv)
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
                "--no-tui",
                "--yes",
            ]
            if engine_id == "cosmic_universe":
                cmd += ["--set", "prefill=512"]
            mgpu_comp = resolve_multi_gpu_plan(engine_id, cards, model, cfg_ov)
            if cards and (pinned or (len(cards) > 1 and "CUDA_VISIBLE_DEVICES" not in st_env)):
                if not supports_parallel_switch([*st_prefix, "launch"], "--gpu"):
                    raise ValueError("当前均衡引擎不支持选卡，请升级专核后重试。")
                cmd += ["--gpu", mgpu_comp["gpu_indices_arg"]]
            if use_spec:
                cmd += ["--drafting", "auto"]
            else:
                cmd += ["--drafting", "off"]
            tier_label = "压缩模式" if engine_id == "cosmic_universe" else "适中模式"
            return _finalize_launch_spec(
                _maybe_wrap_volta_vf(
                    EngineLaunchSpec(
                        engine_id=engine_id,
                        internal_driver="compress_core",
                        command=cmd,
                        env=st_env,
                        port=port,
                        base_url=f"http://127.0.0.1:{port}",
                        stop_command=[*st_prefix, "launch", "--stop", "--data-dir", cfg.strata_data_dir],
                        supports_anthropic_native=True,
                        resolved_options={
                            "mode": mode,
                            "family": family,
                            "model_arg": m_arg,
                            "context": ctx_k,
                            "context_length": ctx,
                            "kv": kv_arg,
                            "kv_managed_by_engine": family in ("qwen36", "qwen4-35b-a3b"),
                            "prefill": 512 if engine_id == "cosmic_universe" else "auto",
                            "actual_backend": customer_engine_display_name(engine_id),
                            "drafting_request": "auto" if use_spec else "off",
                            "heterogeneous_gpus": bool(split_info and split_info["heterogeneous"]),
                            "max_memory": split_info["max_memory"] if split_info else {},
                            "plan_summary": f"{tier_label} · {ctx_k.upper()} 上下文 · KV " +
                                            ("由引擎管理" if family in ("qwen36", "qwen4-35b-a3b") else kv_arg.upper()) +
                                            (" · 投机解码自动选择" if use_spec else " · 投机解码已关闭"),
                        },
                    ),
                    cfg, bins, model,
                ),
                engine_override,
                fallback_reason,
            )

    if engine_id == "vllm":
        vl_py = bins["vllm_python"]
        if not vl_py:
            raise EngineActivationError("并发模式（Cosmic 并发推理核）尚未安装，请前往「引擎与硬件」页一键部署。", remediation="install_engine", requested_engine=engine_override)
        vl_env = env.copy()
        if os.name != "nt":
            venv_root = Path(vl_py).resolve().parent.parent
            for cand in sorted(venv_root.glob("lib/python*/site-packages/nvidia/cu1*"), reverse=True):
                if (cand / "bin" / "nvcc").is_file():
                    vl_env["CUDA_HOME"] = str(cand)
                    vl_env["PATH"] = f"{cand / 'bin'}:{vl_env.get('PATH', '')}"
                    break
        v_caps = probe_vllm_caps(vl_py)
        v_dtype = str(cfg_ov.get("dtype") or "float16").strip()
        v_gpu_util = float(cfg_ov.get("gpu_memory_utilization") or cfg.gpu_memory_utilization or 0.88)
        v_gpu_util = max(0.3, min(0.98, v_gpu_util))
        v_max_len = int(cfg_ov.get("max_model_len") or min(ctx, 65536))
        parallel_args, v_tp, v_pp = vllm_parallel(vl_py, model, cfg_ov, v_caps, vl_env)
        v_eager_explicit = cfg_ov.get("enforce_eager")
        v_eager = False if v_eager_explicit is None else bool(v_eager_explicit)
        extra_raw = str(cfg_ov.get("extra_args") or "").strip()
        extra_low = extra_raw.lower()
        cmd = [
            vl_py, "-X", "utf8", "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--dtype", v_dtype,
            "--gpu-memory-utilization", str(round(v_gpu_util, 2)),
            "--max-model-len", str(v_max_len),
        ]
        cmd += parallel_args
        if v_eager:
            cmd += ["--enforce-eager"]
        if ("--enable-prefix-caching" in v_caps or not v_caps) and "--no-enable-prefix-caching" not in extra_low and "--enable-prefix-caching" not in extra_low:
            cmd += ["--enable-prefix-caching"]
        if ("--enable-chunked-prefill" in v_caps or not v_caps) and "--no-enable-chunked-prefill" not in extra_low and "--enable-chunked-prefill" not in extra_low:
            cmd += ["--enable-chunked-prefill"]
        kv_dtype_req = str(cfg_ov.get("kv_cache_dtype") or "").strip()
        if kv_dtype_req and kv_dtype_req != "auto":
            cmd += ["--kv-cache-dtype", kv_dtype_req]
        elif kv in ("fp8", "q8_0", "iso4", "q4_0", "iso3") and has_multi_turboquant(vl_py) and "--kv-cache-dtype" not in extra_low:
            cmd += ["--kv-cache-dtype", "fp8"]
        if use_spec and "spec_suffix" in v_caps and "--speculative-config" not in extra_low:
            cmd += ["--speculative-config", json.dumps({"method": "suffix"})]
        if extra_raw:
            try:
                cmd += shlex.split(extra_raw, posix=(os.name != "nt"))
            except Exception:
                cmd += extra_raw.split()
        plan_warn = split_info["warnings"][0] if (split_info and split_info.get("warnings")) else ""
        return _finalize_launch_spec(
            _maybe_wrap_volta_vf(
                EngineLaunchSpec(
                    engine_id="vllm",
                    internal_driver="vllm_core",
                    command=cmd,
                    env=vl_env,
                    port=port,
                    base_url=f"http://127.0.0.1:{port}",
                    supports_anthropic_native=False,
                    resolved_options={
                        "mode": mode,
                        "context_length": v_max_len,
                        "dtype": v_dtype,
                        "gpu_memory_utilization": v_gpu_util,
                        "tensor_parallel_size": v_tp,
                        "pipeline_parallel_size": v_pp,
                        "distributed_executor": "ray" if v_pp > 1 else "local",
                        "enforce_eager": v_eager,
                        "enforce_eager_explicit": v_eager_explicit,
                        "prefix_caching": "--enable-prefix-caching" in cmd,
                        "turboquant_preset": kv,
                        "heterogeneous_gpus": bool(split_info and split_info["heterogeneous"]),
                        "max_memory": split_info["max_memory"] if split_info else {},
                        "plan_warning": plan_warn,
                        "plan_summary": f"并发模式 · TP {v_tp} × PP {v_pp} · 显存 {int(v_gpu_util * 100)}% · {v_max_len // 1024}K",
                    },
                ),
                cfg, bins, model,
            ),
            engine_override,
            fallback_reason,
        )

    if engine_id != "standard":
        raise EngineActivationError(f"{customer_engine_display_name(engine_id)} 不可用于当前模型，请检查专核安装和格式。", remediation="check_model_format", requested_engine=engine_override)
    lc_bin = bins.get("llamacpp")
    if not lc_bin:
        raise EngineActivationError("兼容模式（Cosmic 原生推理核）尚未就绪，请前往「引擎与硬件」页一键部署。", remediation="install_engine", requested_engine=engine_override)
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
        use_spec=use_spec,
        allow_cpu_fallback=allow_cpu,
    )
    if not is_mac_ed and not allow_cpu and has_hw_info and int(opts.get("n_gpu_layers", 0)) == 0:
        raise RuntimeError(GPU_REQUIRED_ERROR)
    opts["mode"] = mode
    if split_info:
        opts["heterogeneous_gpus"] = split_info["heterogeneous"]
        opts["max_memory"] = split_info["max_memory"]
        lc_env["COSMIC_GPU_MAX_MEMORY"] = json.dumps(split_info["max_memory"], separators=(",", ":"))
        if split_info["warnings"] and not opts.get("plan_warning"):
            opts["plan_warning"] = split_info["warnings"][0]
    opts["actual_backend"] = customer_engine_display_name(engine_id)
    if fallback_reason:
        opts["fallback_reason"] = fallback_reason
        opts["plan_summary"] = fallback_reason + " · " + opts.get("plan_summary", "")
    if len(cards) > 1 and int(opts.get("n_gpu_layers", 1)) != 0:
        req_split_mode = str(cfg_ov.get("split_mode") or "auto").strip().lower()
        split = layer_args(
            cards,
            caps,
            str(cfg_ov.get("extra_args") or ""),
            bool(model.get("explicit_gpu_ids")),
            split_mode=req_split_mode,
        )
        if split:
            cmd += split
            chosen_split_mode = split[1] if len(split) >= 2 else "layer"
            opts["split_mode"] = chosen_split_mode
            opts["split_weights"] = split[-1]
            if split_info and split_info["heterogeneous"]:
                mix_tag = "异构混搭分层"
            elif chosen_split_mode == "row":
                mix_tag = f"{len(cards)} 卡张量并行"
            else:
                mix_tag = f"{len(cards)} 卡分层"
            opts["plan_summary"] = f"{mix_tag} · " + opts.get("plan_summary", "")
    return _finalize_launch_spec(
        _maybe_wrap_volta_vf(
            EngineLaunchSpec(
                engine_id=engine_id,
                internal_driver="native_cuda_core",
                command=cmd,
                env=lc_env,
                port=port,
                base_url=f"http://127.0.0.1:{port}",
                supports_anthropic_native=False,
                resolved_options=opts,
            ),
            cfg, bins, model,
        ),
        engine_override,
        fallback_reason,
    )
