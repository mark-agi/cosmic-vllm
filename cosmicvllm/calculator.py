from __future__ import annotations

import math
from typing import Any

# Full GPU catalog directly aligned with CosmicAGI official price sheet & inventory (44 GPUs)
GPU_PROFILES: dict[str, dict[str, Any]] = {
    # --- Consumer & High-VRAM Custom Workstation GPUs ---
    "rtx_2080ti_11g": {"name": "RTX 2080 Ti 11G", "group": "消费级 / 魔改大显存", "vram_gib": 11, "bw_gbs": 616, "tflops": 107, "gpu_unlock": True},
    "rtx_2080ti_22g": {"name": "RTX 2080 Ti 22G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 22, "bw_gbs": 616, "tflops": 107, "gpu_unlock": True},
    "rtx_3060_12g": {"name": "RTX 3060 12G", "group": "消费级 / 魔改大显存", "vram_gib": 12, "bw_gbs": 360, "tflops": 51, "gpu_unlock": True},
    "rtx_3070_8g": {"name": "RTX 3070 8G", "group": "消费级 / 魔改大显存", "vram_gib": 8, "bw_gbs": 448, "tflops": 81, "gpu_unlock": True},
    "rtx_3080_10g": {"name": "RTX 3080 10G", "group": "消费级 / 魔改大显存", "vram_gib": 10, "bw_gbs": 760, "tflops": 119, "gpu_unlock": True},
    "rtx_3080_20g": {"name": "RTX 3080 20G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 20, "bw_gbs": 760, "tflops": 119, "gpu_unlock": True},
    "rtx_3090_24g": {"name": "RTX 3090 24G", "group": "消费级 / 魔改大显存", "vram_gib": 24, "bw_gbs": 936, "tflops": 142, "gpu_unlock": True},
    "rtx_4060ti_16g": {"name": "RTX 4060 Ti 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 288, "tflops": 88, "gpu_unlock": True},
    "rtx_4070_12g": {"name": "RTX 4070 12G", "group": "消费级 / 魔改大显存", "vram_gib": 12, "bw_gbs": 504, "tflops": 116, "gpu_unlock": True},
    "rtx_4070ti_16g": {"name": "RTX 4070 Ti 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 672, "tflops": 176, "gpu_unlock": True},
    "rtx_4080_16g": {"name": "RTX 4080 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 717, "tflops": 195, "gpu_unlock": True},
    "rtx_4080s_16g": {"name": "RTX 4080 SUPER 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 736, "tflops": 209, "gpu_unlock": True},
    "rtx_4080_32g": {"name": "RTX 4080 32G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 32, "bw_gbs": 717, "tflops": 195, "gpu_unlock": True},
    "rtx_4080s_32g": {"name": "RTX 4080 SUPER 32G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 32, "bw_gbs": 736, "tflops": 209, "gpu_unlock": True},
    "rtx_4090_24g": {"name": "RTX 4090 24G", "group": "消费级 / 魔改大显存", "vram_gib": 24, "bw_gbs": 1008, "tflops": 330, "gpu_unlock": True},
    "rtx_4090d_24g": {"name": "RTX 4090D 24G", "group": "消费级 / 魔改大显存", "vram_gib": 24, "bw_gbs": 1008, "tflops": 295, "gpu_unlock": True},
    "rtx_4090_48g": {"name": "RTX 4090 48G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 48, "bw_gbs": 1008, "tflops": 330, "gpu_unlock": True},
    "rtx_4090d_48g": {"name": "RTX 4090D 48G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 48, "bw_gbs": 1008, "tflops": 295, "gpu_unlock": True},
    "rtx_5060ti_16g": {"name": "RTX 5060 Ti 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 448, "tflops": 120, "gpu_unlock": False, "note": "Blackwell 架构原生已全速解锁，无需 GPU Unlock"},
    "rtx_5070ti_16g": {"name": "RTX 5070 Ti 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 896, "tflops": 220, "gpu_unlock": False, "note": "Blackwell 架构原生已全速解锁，无需 GPU Unlock"},
    "rtx_5080_16g": {"name": "RTX 5080 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 960, "tflops": 270, "gpu_unlock": False, "note": "Blackwell 架构原生已全速解锁，无需 GPU Unlock"},
    "rtx_5090dv2_24g": {"name": "RTX 5090D v2 24G", "group": "消费级 / 魔改大显存", "vram_gib": 24, "bw_gbs": 1344, "tflops": 360, "gpu_unlock": False, "note": "Blackwell 架构原生支持 FP4/BF16，无需 GPU Unlock"},
    "rtx_5090_32g": {"name": "RTX 5090 32G", "group": "消费级 / 魔改大显存", "vram_gib": 32, "bw_gbs": 1792, "tflops": 419, "gpu_unlock": False, "hyper_core": True, "note": "Blackwell 架构原生全速 + 支持 Linux 极致模式专核"},
    # --- Enterprise & Data Center GPUs ---
    "tesla_t4_16g": {"name": "Tesla T4 16G", "group": "数据中心 / 企业级", "vram_gib": 16, "bw_gbs": 320, "tflops": 65, "gpu_unlock": False, "note": "Turing 数据中心卡，推荐 FP16 / INT8 推理"},
    "tesla_p100_16g": {"name": "Tesla P100 16G", "group": "数据中心 / 企业级", "vram_gib": 16, "bw_gbs": 732, "tflops": 21, "gpu_unlock": False, "note": "Pascal 架构不支持 BF16，推荐 FP16"},
    "tesla_p40_24g": {"name": "Tesla P40 24G", "group": "数据中心 / 企业级", "vram_gib": 24, "bw_gbs": 346, "tflops": 47, "gpu_unlock": False, "note": "Pascal 架构老卡，仅适合轻量低并发推理"},
    "v100_16g": {"name": "Tesla V100 16G (PCIe)", "group": "数据中心 / 企业级", "vram_gib": 16, "bw_gbs": 900, "tflops": 112, "gpu_unlock": False, "volta_revive": True},
    "v100_32g": {"name": "Tesla V100 32G (PCIe)", "group": "数据中心 / 企业级", "vram_gib": 32, "bw_gbs": 900, "tflops": 112, "gpu_unlock": False, "volta_revive": True, "hyper_core": True},
    "v100_sxm2_16g": {"name": "Tesla V100 SXM2 16G (NVLink)", "group": "数据中心 / 企业级", "vram_gib": 16, "bw_gbs": 900, "tflops": 125, "gpu_unlock": False, "volta_revive": True},
    "v100_sxm2_32g": {"name": "Tesla V100 SXM2 32G (NVLink)", "group": "数据中心 / 企业级", "vram_gib": 32, "bw_gbs": 900, "tflops": 125, "gpu_unlock": False, "volta_revive": True, "hyper_core": True},
    "a10_24g": {"name": "NVIDIA A10 24G", "group": "数据中心 / 企业级", "vram_gib": 24, "bw_gbs": 600, "tflops": 125, "gpu_unlock": False},
    "l4_24g": {"name": "NVIDIA L4 24G", "group": "数据中心 / 企业级", "vram_gib": 24, "bw_gbs": 300, "tflops": 121, "gpu_unlock": False},
    "l20_48g": {"name": "NVIDIA L20 48G", "group": "数据中心 / 企业级", "vram_gib": 48, "bw_gbs": 864, "tflops": 119, "gpu_unlock": False},
    "l40_48g": {"name": "NVIDIA L40 48G", "group": "数据中心 / 企业级", "vram_gib": 48, "bw_gbs": 864, "tflops": 181, "gpu_unlock": False},
    "l40s_48g": {"name": "NVIDIA L40S 48G", "group": "数据中心 / 企业级", "vram_gib": 48, "bw_gbs": 864, "tflops": 362, "gpu_unlock": False},
    "rtx_6000_ada_48g": {"name": "RTX 6000 Ada 48G", "group": "数据中心 / 企业级", "vram_gib": 48, "bw_gbs": 960, "tflops": 364, "gpu_unlock": False},
    "a100_40g": {"name": "NVIDIA A100 40G", "group": "数据中心 / 企业级", "vram_gib": 40, "bw_gbs": 1555, "tflops": 312, "gpu_unlock": False, "note": "Ampere 数据中心卡，原生全精度高速推理"},
    "a100_80g": {"name": "NVIDIA A100 80G", "group": "数据中心 / 企业级", "vram_gib": 80, "bw_gbs": 2039, "tflops": 312, "gpu_unlock": False, "note": "Ampere 80G 大带宽数据中心卡，原生高速推理"},
    "h20_96g": {"name": "NVIDIA H20 96G", "group": "数据中心 / 企业级", "vram_gib": 96, "bw_gbs": 4000, "tflops": 148, "gpu_unlock": False},
    "h20_141g": {"name": "NVIDIA H20 141G", "group": "数据中心 / 企业级", "vram_gib": 141, "bw_gbs": 4800, "tflops": 148, "gpu_unlock": False},
    "h100_80g": {"name": "NVIDIA H100 80G", "group": "数据中心 / 企业级", "vram_gib": 80, "bw_gbs": 3350, "tflops": 989, "gpu_unlock": False},
    "h800_80g": {"name": "NVIDIA H800 80G", "group": "数据中心 / 企业级", "vram_gib": 80, "bw_gbs": 3350, "tflops": 989, "gpu_unlock": False},
    "h200_141g": {"name": "NVIDIA H200 141G", "group": "数据中心 / 企业级", "vram_gib": 141, "bw_gbs": 4800, "tflops": 989, "gpu_unlock": False},
    "b200_192g": {"name": "NVIDIA B200 192G", "group": "数据中心 / 企业级", "vram_gib": 192, "bw_gbs": 8000, "tflops": 2250, "gpu_unlock": False},
    # --- Apple Silicon Unified Memory (macOS arm64 · Metal) ---
    "apple_m1_8g": {"name": "Apple M1 8G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 8, "bw_gbs": 68, "tflops": 2.6, "gpu_unlock": False, "unified_memory": True, "note": "CPU 和 GPU 共享统一内存，实际速度受核心数和后台负载影响"},
    "apple_m1_16g": {"name": "Apple M1 16G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 16, "bw_gbs": 68, "tflops": 2.6, "gpu_unlock": False, "unified_memory": True, "note": "Apple M1 · 68 GB/s 带宽 · 支持 Cosmic 苹果速度模式"},
    "apple_m2_8g": {"name": "Apple M2 8G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 8, "bw_gbs": 100, "tflops": 3.6, "gpu_unlock": False, "unified_memory": True, "note": "CPU 和 GPU 共享统一内存，实际速度受核心数和后台负载影响"},
    "apple_m2_16g": {"name": "Apple M2 16G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 16, "bw_gbs": 100, "tflops": 3.6, "gpu_unlock": False, "unified_memory": True, "note": "CPU 和 GPU 共享统一内存，实际速度受核心数和后台负载影响"},
    "apple_m2_24g": {"name": "Apple M2 24G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 24, "bw_gbs": 100, "tflops": 3.6, "gpu_unlock": False, "unified_memory": True, "note": "Apple M2 · 100 GB/s 带宽 · 支持 Cosmic 苹果速度模式"},
    "apple_m3_8g": {"name": "Apple M3 8G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 8, "bw_gbs": 100, "tflops": 4.1, "gpu_unlock": False, "unified_memory": True, "note": "CPU 和 GPU 共享统一内存，实际速度受核心数和后台负载影响"},
    "apple_m3_16g": {"name": "Apple M3 16G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 16, "bw_gbs": 100, "tflops": 4.1, "gpu_unlock": False, "unified_memory": True, "note": "CPU 和 GPU 共享统一内存，实际速度受核心数和后台负载影响"},
    "apple_m3_24g": {"name": "Apple M3 24G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 24, "bw_gbs": 100, "tflops": 4.1, "gpu_unlock": False, "unified_memory": True, "note": "Apple M3 · 100 GB/s 带宽 · 支持 Cosmic 苹果速度模式"},
    "apple_m4_16g": {"name": "Apple M4 16G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 16, "bw_gbs": 120, "tflops": 4.6, "gpu_unlock": False, "unified_memory": True, "note": "Apple M4 · 120 GB/s 带宽 · 推荐 1.5B–8B 4-bit 苹果速度模式"},
    "apple_m4_32g": {"name": "Apple M4 32G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 32, "bw_gbs": 120, "tflops": 4.6, "gpu_unlock": False, "unified_memory": True, "note": "CPU 和 GPU 共享统一内存，实际速度受核心数和后台负载影响"},
    "apple_m4_24g": {"name": "Apple M4 24G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 24, "bw_gbs": 120, "tflops": 4.6, "gpu_unlock": False, "unified_memory": True, "note": "Apple M4 24G · 120 GB/s 带宽 · 流畅运行 8B–30B 4-bit 稀疏模型"},
    "apple_m4_pro_48g": {"name": "Apple M4 Pro 48G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 48, "bw_gbs": 273, "tflops": 9.2, "gpu_unlock": False, "unified_memory": True, "note": "273 GB/s 高带宽统一内存 · 35B MoE 极速满血推理"},
    "apple_m4_max_64g": {"name": "Apple M4 Max 64G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 64, "bw_gbs": 410, "tflops": 15.0, "gpu_unlock": False, "unified_memory": True, "note": "410 GB/s 超宽统一内存 · 可全量驻留 72B 4-bit 大模型"},
    "apple_m4_max_128g": {"name": "Apple M4 Max 128G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 128, "bw_gbs": 546, "tflops": 18.4, "gpu_unlock": False, "unified_memory": True, "note": "546 GB/s 旗舰统一内存 · 轻松运行 125B–200B 4-bit 旗舰模型"},
    "apple_m3_ultra_256g": {"name": "Apple M3 Ultra 256G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 256, "bw_gbs": 819, "tflops": 27.0, "gpu_unlock": False, "unified_memory": True, "note": "819 GB/s 超级统一内存工作站 · 单机直跑 235B–405B 模型"},
    "apple_m3_ultra_512g": {"name": "Apple M3 Ultra 512G 统一内存", "group": "Apple Silicon (统一内存)", "vram_gib": 512, "bw_gbs": 819, "tflops": 27.0, "gpu_unlock": False, "unified_memory": True, "note": "512G 海量统一内存 · 单机直接驻留 DeepSeek 671B 满血模型"},
}

QUANT_MULTIPLIERS: dict[str, dict[str, Any]] = {
    "q2": {"label": "Q2 极限压缩 (2-bit / 超大模型)", "bytes_per_param": 0.34, "kv_bytes_per_tok_factor": 0.32},
    "q4": {"label": "Q4 高压缩 (4-bit)", "bytes_per_param": 0.56, "kv_bytes_per_tok_factor": 0.40},
    "q8": {"label": "Q8 均衡精度 (8-bit)", "bytes_per_param": 1.06, "kv_bytes_per_tok_factor": 0.58},
    "fp16": {"label": "FP16 原生无损 (16-bit)", "bytes_per_param": 2.04, "kv_bytes_per_tok_factor": 1.00},
}

# Inference engine modes exposed to the Calculator UI (Frozen Canonical Taxonomy)
INFERENCE_MODES: dict[str, dict[str, Any]] = {
    "auto": {"label": "智能推荐 (自动匹配)", "short": "智能推荐", "display_name": "Cosmic 智能调度", "note": "按容量估算，实际能否加载还需检查模型格式与引擎兼容性"},
    "cosmic_turbo": {"label": "速度模式", "short": "速度模式", "display_name": "Cosmic 极速引擎", "note": "全显存高速解码 + 投机加速与连续批处理"},
    "cosmic_compress": {"label": "适中模式", "short": "适中模式", "display_name": "Cosmic 均衡引擎", "note": "动态热专家缓存 + KV 压缩，兼顾显存与交互速度"},
    "cosmic_universe": {"label": "压缩模式", "short": "压缩模式", "display_name": "Cosmic 压缩引擎", "note": "极限显存/内存协同分层与大参数 MoE 加速"},
    "cosmic_hyper": {"label": "极致模式", "short": "极致模式", "display_name": "Cosmic 专核引擎", "note": "Linux 架构专调单卡超高速专核 (V100 / SM120)"},
    "standard": {"label": "兼容模式", "short": "兼容模式", "display_name": "Cosmic 原生推理核", "note": "开放全手动分层/KV 参数与基准对照"},
    "vllm": {"label": "并发模式", "short": "并发模式", "display_name": "Cosmic 并发推理核", "note": "高并发全显存 Safetensors 多卡张量/流水线并行"},
}

INFERENCE_MODE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "智能推荐": "auto",
    "cosmic_turbo": "cosmic_turbo",
    "max_speed": "cosmic_turbo",
    "速度模式": "cosmic_turbo",
    "极速模式": "cosmic_turbo",
    "超极速模式": "cosmic_turbo",
    "freetoken": "cosmic_turbo",
    "cosmic_compress": "cosmic_compress",
    "balanced": "cosmic_compress",
    "适中模式": "cosmic_compress",
    "中档模式": "cosmic_compress",
    "strata": "cosmic_compress",
    "cosmic_universe": "cosmic_universe",
    "memory_tier": "cosmic_universe",
    "压缩模式": "cosmic_universe",
    "超级压缩模式": "cosmic_universe",
    "ktransformers": "cosmic_universe",
    "kt": "cosmic_universe",
    "cosmic_hyper": "cosmic_hyper",
    "hyper_speed": "cosmic_hyper",
    "极致模式": "cosmic_hyper",
    "单卡极限": "cosmic_hyper",
    "单卡极限工具": "cosmic_hyper",
    "ninfer": "cosmic_hyper",
    "ninfer-v100": "cosmic_hyper",
    "standard": "standard",
    "兼容模式": "standard",
    "llamacpp": "standard",
    "llama.cpp": "standard",
    "vllm": "vllm",
    "并发模式": "vllm",
}


def normalize_inference_mode(raw: str | None) -> str:
    if not raw:
        return "auto"
    key = str(raw).strip().lower()
    if key in INFERENCE_MODES:
        return key
    return INFERENCE_MODE_ALIASES.get(key, INFERENCE_MODE_ALIASES.get(str(raw).strip(), "auto"))

# Strictly ascending model parameter catalog from 0.5B all the way to 3000B
# Paired Dense + MoE coverage across parameter tiers for side-by-side comparison
MODEL_SPECS: list[dict[str, Any]] = [
    {"id": "m-0.5b", "name": "0.5B 轻量级稠密模型", "example": "Qwen2.5-0.5B", "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "params_b": 0.5, "active_b": 0.5, "is_moe": False, "min_ctx_k": 4, "mid_ctx_k": 16, "max_ctx_k": 32, "kv_mb_per_1k_fp16": 24, "spec_mult": 1.0},
    {"id": "m-1.5b", "name": "1.5B 端侧稠密模型", "example": "Qwen2.5-1.5B", "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "params_b": 1.5, "active_b": 1.5, "is_moe": False, "min_ctx_k": 4, "mid_ctx_k": 16, "max_ctx_k": 32, "kv_mb_per_1k_fp16": 48, "spec_mult": 1.0},
    {"id": "m-3b", "name": "3B 轻量稠密模型", "example": "Qwen2.5-3B / Llama-3.2-3B", "repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF", "params_b": 3.0, "active_b": 3.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 64, "kv_mb_per_1k_fp16": 72, "spec_mult": 1.0},
    {"id": "m-3b-moe", "name": "3B 微型稀疏 MoE", "example": "Qwen-MoE-3B-A0.8B 端侧稀疏", "repo_id": "", "params_b": 3.0, "active_b": 0.8, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 64, "kv_mb_per_1k_fp16": 44, "spec_mult": 1.08},
    {"id": "m-8b-moe", "name": "7B–8B 轻量化 MoE", "example": "OLMoE-1B-7B (激活 1.3B)", "repo_id": "", "params_b": 7.0, "active_b": 1.3, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 64, "kv_mb_per_1k_fp16": 76, "spec_mult": 1.10},
    {"id": "m-8b", "name": "8B 通用主力稠密模型", "example": "Qwen3-8B / Llama-3.1-8B", "repo_id": "unsloth/Qwen3-8B-GGUF", "params_b": 8.0, "active_b": 8.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 128, "spec_mult": 1.0},
    {"id": "m-14b", "name": "14B 高密推理稠密模型", "example": "Qwen3-14B", "repo_id": "unsloth/Qwen3-14B-GGUF", "params_b": 14.0, "active_b": 14.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 160, "spec_mult": 1.0},
    {"id": "m-16b-moe", "name": "16B 轻量稀疏 MoE", "example": "DeepSeek-V2-Lite 16B-A2.4B", "repo_id": "", "params_b": 16.0, "active_b": 2.4, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 88, "spec_mult": 1.15},
    {"id": "m-27b", "name": "27B 稠密专业模型", "example": "Gemma-3-27B / Qwen3.8-27B", "repo_id": "unsloth/Qwen3.8-27B-GGUF", "params_b": 27.0, "active_b": 27.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 200, "spec_mult": 1.0},
    {"id": "m-32b", "name": "32B 旗舰稠密模型", "example": "Qwen3-32B / QwQ-32B", "repo_id": "unsloth/Qwen3-32B-GGUF", "params_b": 32.0, "active_b": 32.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 240, "spec_mult": 1.0},
    {"id": "m-35b-moe", "name": "35B MoE 稀疏极速模型", "example": "Qwen3.6-35B-A3B / Qwen3-30B-A3B", "repo_id": "unsloth/Qwen3.6-35B-A3B-GGUF", "params_b": 35.0, "active_b": 3.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 110, "spec_mult": 1.32},
    {"id": "m-72b", "name": "72B 大型稠密模型", "example": "Qwen2.5-72B / Llama-3.3-70B", "repo_id": "Qwen/Qwen2.5-72B-Instruct-GGUF", "params_b": 72.0, "active_b": 72.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 320, "spec_mult": 1.0},
    {"id": "m-80b-moe", "name": "80B MoE 高效稀疏模型", "example": "Qwen3-Next-80B-A3B / Mixtral-8x7B 级", "repo_id": "", "params_b": 80.0, "active_b": 3.5, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 132, "spec_mult": 1.28},
    {"id": "m-123b", "name": "123B 超大稠密模型", "example": "Mistral-Large-123B", "repo_id": "", "params_b": 123.0, "active_b": 123.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 384, "spec_mult": 1.0},
    {"id": "m-125b-moe", "name": "125B MoE 百亿旗舰模型", "example": "Qwen3.8-Flash-Next 125B / GPT-OSS-120B", "repo_id": "unsloth/Qwen3.8-Flash-Next-GGUF", "params_b": 125.0, "active_b": 4.2, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 160, "spec_mult": 1.26},
    {"id": "m-200b", "name": "200B 超大型稠密模型", "example": "200B Enterprise Dense", "repo_id": "", "params_b": 200.0, "active_b": 200.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 432, "spec_mult": 1.0},
    {"id": "m-235b-moe", "name": "235B MoE 大型稀疏模型", "example": "Qwen3-235B-A22B", "repo_id": "unsloth/Qwen3-235B-A22B-GGUF", "params_b": 235.0, "active_b": 22.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 260, "spec_mult": 1.20},
    {"id": "m-300b", "name": "300B 企业级超大稠密", "example": "300B Flagship Dense", "repo_id": "", "params_b": 300.0, "active_b": 300.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 472, "spec_mult": 1.0},
    {"id": "m-405b", "name": "405B 顶级稠密模型", "example": "Llama-3.1-405B", "repo_id": "bartowski/Meta-Llama-3.1-405B-Instruct-GGUF", "params_b": 405.0, "active_b": 405.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 504, "spec_mult": 1.0},
    {"id": "m-500b-moe", "name": "500B MoE 超旗舰稀疏模型", "example": "DeepSeek-V4.1-Flash 500B", "repo_id": "unsloth/DeepSeek-R1-0528-GGUF", "params_b": 500.0, "active_b": 16.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 220, "spec_mult": 1.28},
    {"id": "m-671b-moe", "name": "671B MoE 满血旗舰模型", "example": "DeepSeek-R1 / V3 671B", "repo_id": "unsloth/DeepSeek-R1-0528-GGUF", "params_b": 671.0, "active_b": 37.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 240, "spec_mult": 1.25},
    {"id": "m-1000b-moe", "name": "1000B (1T) 万亿级稀疏模型", "example": "1T-A45B Frontier MoE", "repo_id": "", "params_b": 1000.0, "active_b": 45.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 320, "spec_mult": 1.22},
    {"id": "m-1500b-moe", "name": "1500B (1.5T) 超巨型稀疏模型", "example": "1.5T-A60B MoE", "repo_id": "", "params_b": 1500.0, "active_b": 60.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 384, "spec_mult": 1.20},
    {"id": "m-2000b-moe", "name": "2000B (2T) 集群稀疏模型", "example": "2T-A80B MoE", "repo_id": "", "params_b": 2000.0, "active_b": 80.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 448, "spec_mult": 1.18},
    {"id": "m-2600b-moe", "name": "2600B (2.6T) 前沿超大模型", "example": "2.6T-A96B MoE", "repo_id": "", "params_b": 2600.0, "active_b": 96.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 512, "spec_mult": 1.16},
    {"id": "m-3000b-moe", "name": "3000B (3T) 极限参数架构", "example": "3T-A110B MoE", "repo_id": "", "params_b": 3000.0, "active_b": 110.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 576, "spec_mult": 1.15},
]


# Full file lengths, including auxiliary tensors and mixed-precision blocks.
# A Q2/Q4 class alone does not determine bytes per parameter. Never infer
# these sizes for unrelated models (including custom models of equal size).
_REFERENCE_WEIGHTS = {
    ("m-1.5b", "q4"): ("Qwen2.5-1.5B Instruct Q4_K_M", 1_117_320_736),
    ("m-27b", "q4"): ("Qwen3.6-27B Q4_K_M", 16_547_398_784),
    ("m-35b-moe", "q4"): ("Qwen3.6-35B-A3B UD-Q4_K_XL", 22_360_456_160),
    ("m-125b-moe", "q2"): ("Qwen3.8-Flash-Next GSQ-RCO Q2_0", 66_423_878_624),
}


def _pcie_bandwidth_gbs(pcie_gen: int) -> float:
    g = max(3, min(int(pcie_gen), 6))
    return {3: 11.9, 4: 24.5, 5: 48.0, 6: 96.0}.get(g, 24.5)


def _ram_bandwidth_gbs(ram_gen: str, channels: int) -> float:
    ch = max(1, min(int(channels), 24))
    per_ch = 36.0 if str(ram_gen).lower().startswith("ddr5") else 16.5
    return round(per_ch * ch * 0.86, 1)


def estimate_hardware_performance(
    gpu_model: str = "rtx_3080_20g",
    gpu_count: int = 1,
    ram_gb: int = 128,
    pcie_gen: int | str = 4,
    ram_type: str = "ddr5",
    ram_channels: int = 4,
    ssd_gb: int = 1000,
    hdd_gb: int = 4000,
    hdd_tb: float | None = None,
    quant_level: str = "q4",
    concurrency: int = 1,
    context_k: int = 8,
    context_tier: str = "custom",  # "min" | "mid" | "max" | "custom"
    linux_gpu_unlock: bool = False,
    edition: str = "windows",
    arch_filter: str = "all",  # "all" | "dense" | "moe"
    inference_mode: str = "auto",  # "auto" | "cosmic_turbo" | "cosmic_compress" | "cosmic_universe" | "standard" | "vllm"
    custom_params_b: float | None = None,
    custom_is_moe: bool = False,
    custom_active_b: float | None = None,
    extra_gpus: list[dict[str, Any]] | None = None,
    custom_weight_gib: float | None = None,
) -> dict[str, Any]:
    if gpu_model not in GPU_PROFILES:
        raise ValueError("请指定列表中的显卡型号。")
    gpu = GPU_PROFILES[gpu_model]
    if custom_weight_gib is not None and (not math.isfinite(custom_weight_gib) or custom_weight_gib <= 0):
        raise ValueError("实际权重大小必须为正数。")
    gcnt = max(1, min(int(gpu_count), 64))
    extra_entries: list[tuple[str, dict[str, Any], int]] = []
    if extra_gpus:
        for item in extra_gpus:
            if not isinstance(item, dict):
                continue
            ek = str(item.get("gpu_model") or "").strip()
            ec = max(1, min(int(item.get("gpu_count") or 1), 64))
            if ek not in GPU_PROFILES or GPU_PROFILES[ek].get("unified_memory") or gpu.get("unified_memory"):
                raise ValueError("混合显卡列表需要使用受支持的独立显卡。")
            if ek == gpu_model:
                gcnt += ec
            else:
                extra_entries.append((ek, GPU_PROFILES[ek], ec))
    if gcnt + sum(c for _, _, c in extra_entries) > 64:
        raise ValueError("最多计算 64 张显卡。")
    is_hetero = bool(extra_entries) and not bool(gpu.get("unified_memory"))
    ram_int = max(8, int(round(ram_gb)))
    if isinstance(pcie_gen, str):
        digits = "".join(c for c in pcie_gen if c.isdigit())
        pcie_int = int(digits) if digits else 4
    else:
        pcie_int = int(pcie_gen)
    pcie_int = max(3, min(pcie_int, 5))

    ram_gen = "ddr5" if "ddr5" in str(ram_type).lower() else "ddr4"
    ch_int = int(ram_channels)
    if "8ch" in str(ram_type).lower():
        ch_int = max(ch_int, 8)
    elif "4ch" in str(ram_type).lower():
        ch_int = max(ch_int, 4)
    elif "desktop" in str(ram_type).lower():
        ch_int = 2
    ch_int = max(1, min(ch_int, 24))

    ssd_int = max(0, int(round(ssd_gb)))
    if hdd_tb is not None and hdd_gb == 4000:
        hdd_int = max(0, int(round(float(hdd_tb) * 1000)))
    else:
        hdd_int = max(0, int(round(hdd_gb)))

    q_key = quant_level.lower() if quant_level.lower() in QUANT_MULTIPLIERS else "q4"
    q_info = QUANT_MULTIPLIERS[q_key]
    req_conc = max(1, min(int(concurrency), 256))
    ctx_tier = context_tier.lower() if str(context_tier).lower() in ("min", "mid", "max", "custom") else "custom"
    custom_ctx_k = max(2, min(int(context_k), 1000))
    arch_f = str(arch_filter or "all").strip().lower()
    if arch_f not in ("all", "dense", "moe"):
        arch_f = "all"
    mode_req = normalize_inference_mode(inference_mode)

    ram_bw = _ram_bandwidth_gbs(ram_gen, ch_int)
    ram_eff_base = max(6.0, round(ram_bw * 0.78, 1))
    pcie_bw = _pcie_bandwidth_gbs(pcie_int)
    # PCIe effective H2D/D2H bandwidth directly reflects PCIe 3.0 (9.8) vs 4.0 (20.1) vs 5.0 (39.4 GB/s)
    pcie_eff = max(6.0, round(pcie_bw * 0.82, 1))
    pcie_prefill_factor = {3: 0.78, 4: 0.90, 5: 1.00}.get(pcie_int, 0.90)
    ssd_load_bw = {3: 2.6, 4: 4.8, 5: 7.5}.get(pcie_int, 4.8)

    is_unified = bool(gpu.get("unified_memory"))
    if is_unified:
        gcnt = 1
        total_vram = gpu["vram_gib"]
        total_tflops = float(gpu["tflops"])
        # Apple Silicon Metal wired memory budget: ~75% on <=36GB Macs, ~82% on 48GB-512GB Macs
        usable_vram = round(max(4.0, total_vram * (0.75 if total_vram <= 36 else 0.82)), 1)
        usable_ram = 0.0
        unified_pool = usable_vram
        ram_int = int(total_vram)
        ram_bw = float(gpu["bw_gbs"])
        ram_eff_base = round(ram_bw * 0.80, 1)
        pcie_bw = float(gpu["bw_gbs"])
        pcie_eff = float(gpu["bw_gbs"])
        pcie_prefill_factor = 1.0
        ssd_load_bw = 5.5
        vram_bw = float(gpu["bw_gbs"])
        gpu_display_name = gpu["name"]
    elif is_hetero:
        all_entries = [(gpu_model, gpu, gcnt), *extra_entries]
        total_vram = sum(p["vram_gib"] * c for _, p, c in all_entries)
        usable_vram = sum((p["vram_gib"] - min(2.0, p["vram_gib"] * 0.14)) * c for _, p, c in all_entries)
        total_tflops = sum(float(p["tflops"]) * c for _, p, c in all_entries)
        usable_ram = max(4.0, ram_int - min(10.0, ram_int * 0.12))
        unified_pool = usable_vram + usable_ram
        # Heterogeneous layer-split pipeline bandwidth: VRAM-weighted harmonic mean * inter-GPU factor
        inv_bw_sum = 0.0
        for _, p, c in all_entries:
            bw_mult = 0.86 if p.get("volta_revive") else 1.0
            share = (p["vram_gib"] * c) / max(total_vram, 1.0)
            inv_bw_sum += share / max(p["bw_gbs"] * bw_mult, 10.0)
        vram_bw = (1.0 / max(inv_bw_sum, 1e-6)) * 0.96
        gpu_display_name = " + ".join((f"{c}×{p['name']}" if c > 1 else p["name"]) for _, p, c in all_entries)
    else:
        total_vram = gpu["vram_gib"] * gcnt
        usable_vram = max(2.0, total_vram - min(2.0 * gcnt, total_vram * 0.14))
        total_tflops = float(gpu["tflops"]) * gcnt
        usable_ram = max(4.0, ram_int - min(10.0, ram_int * 0.12))
        unified_pool = usable_vram + usable_ram

        # Volta sm_70 HBM2 Q4 dequant lacks native INT4 Tensor Core instructions (~0.86 effective BW factor vs Ampere/Ada)
        bw_mult = 0.86 if gpu.get("volta_revive") else 1.0
        has_nvlink = any(k in gpu_model.lower() for k in ("sxm", "a100", "h100", "h200", "h800", "h20_", "b200"))
        # CRITICAL PHYSICS CALIBRATION (v4.6):
        # - Pipeline / layer-split engines (llama.cpp, cosmic_turbo, cosmic_compress, cosmic_universe) execute ONE GPU per layer
        #   in sequence: multi-GPU scales VRAM CAPACITY (fitting larger models in VRAM), NOT 2x-8x single-stream decode bandwidth!
        # - Only true Tensor Parallelism (vLLM TP>=2) splits matrix rows across GPUs simultaneously.
        if gcnt == 1:
            vram_bw = gpu["bw_gbs"] * bw_mult
        elif mode_req == "vllm":
            tp_scale = 0.78 if has_nvlink else {3: 0.48, 4: 0.62, 5: 0.72}.get(pcie_int, 0.58)
            vram_bw = gpu["bw_gbs"] * bw_mult * (1.0 + tp_scale * min(gcnt - 1, 7) * (0.90 if gcnt >= 4 else 1.0))
        else:
            inter_hop = 0.96 if has_nvlink else {3: 0.91, 4: 0.94, 5: 0.96}.get(pcie_int, 0.93)
            vram_bw = gpu["bw_gbs"] * bw_mult * inter_hop
        gpu_display_name = gpu["name"]
    gpu_supports_unlock = bool(gpu.get("gpu_unlock")) or any(bool(p.get("gpu_unlock")) for _, p, _ in extra_entries)
    # Hardware support or a UI flag does not verify that a patch is active.
    effective_unlock = False
    usable_ssd = ssd_int
    cards = [(gpu, gcnt), *((p, n) for _, p, n in extra_entries)]
    volta_share = sum(p["vram_gib"] * n for p, n in cards if p.get("volta_revive")) / total_vram

    def weight_gib(spec: dict[str, Any]) -> float:
        if spec["id"] == "custom" and custom_weight_gib is not None:
            return custom_weight_gib
        ref = _REFERENCE_WEIGHTS.get((spec["id"], q_key))
        return ref[1] / 2**30 if ref else float(spec["params_b"]) * q_info["bytes_per_param"]

    def storage(size: float) -> tuple[bool, int, str]:
        # The calculator inputs are free space on a single candidate volume.
        needed = size * 1.05
        if needed <= usable_ssd:
            return True, math.ceil(size / ssd_load_bw), f"PCIe {pcie_int}.0 NVMe 读盘估算"
        if needed <= hdd_int:
            return True, math.ceil(size / 0.16), "机械盘读盘估算"
        return False, 0, "单盘可用空间不足（含 5% 余量）"

    kv_mode_mult = 1.05 if mode_req == "vllm" else 1.0
    ram_eff = ram_eff_base

    def _eval_at_ctx(spec: dict[str, Any], target_ctx_k: int) -> dict[str, Any]:
        params_b = float(spec["params_b"])
        active_b = float(spec["active_b"])
        is_moe = bool(spec["is_moe"])
        # Auto placement for dense GGUF on discrete cards uses llama.cpp.
        profile = "standard" if mode_req == "auto" and not (is_unified or is_moe) else mode_req
        size_gib = weight_gib(spec)
        active_gib = max(0.25, active_b * q_info["bytes_per_param"])
        if not is_moe and spec["id"] == "custom" and custom_weight_gib is not None:
            active_gib = size_gib
        ctx_k = max(2, min(int(target_ctx_k), int(spec["max_ctx_k"])))

        kv_per_1k_gib = (spec["kv_mb_per_1k_fp16"] * q_info["kv_bytes_per_tok_factor"] * kv_mode_mult) / 1024.0
        kv_per_stream_gib = max(0.05, kv_per_1k_gib * ctx_k)
        # Typical active filled KV length grows sublinearly with allocated window (calibrated to 8K/32K/128K/256K real runs)
        eff_filled_k = min(ctx_k, 8.0) * 0.35 + max(0.0, ctx_k - 8.0) * 0.045
        kv_read_gib = max(0.02, kv_per_1k_gib * eff_filled_k)
        kv_total_pool_budget = max(0.0, unified_pool - size_gib)

        status = "insufficient"
        tier_label = "内存不足"
        mode_label = "需要更高显存/内存"
        single_tps = 0.0
        prefill_tps = 0.0
        vram_hit_pct = 0.0
        max_conc = 0
        conc_per_user_tps = 0.0
        total_conc_tps = 0.0
        loadable_ctx_k = 0
        kv_active_total_gib = round(kv_per_stream_gib * req_conc, 2)

        # Realistic FlashAttention-2 long-context overhead
        attn_pen = 0.000008 * max(0, ctx_k - 8) / (1.0 + 0.0025 * max(0, ctx_k - 8))

        # Cosmic high-concurrency engine requires weights + at least 1 stream KV to reside inside VRAM/Unified Memory
        if size_gib + kv_per_stream_gib > (usable_vram if profile == "vllm" else unified_pool):
            return {
                "ctx_k": ctx_k,
                "size_gib": size_gib,
                "status": "insufficient",
                "tier_label": "统一内存不足" if is_unified else ("此配置需全装显存" if profile == "vllm" else "权重与 KV 超出可用内存"),
                "mode_label": INFERENCE_MODES[profile]["short"],
                "decode_tps": 0.0,
                "prefill_tps": 0.0,
                "max_concurrency": 0,
                "concurrent_per_user_tps": 0.0,
                "total_concurrent_tps": 0.0,
                "max_context_k": 0,
                "kv_cache_gib": round(kv_per_stream_gib, 2),
                "kv_active_total_gib": kv_active_total_gib,
                "vram_hit_pct": 0.0,
            }

        if size_gib + kv_per_stream_gib <= usable_vram:
            vram_free_after_weights = max(0.0, usable_vram - size_gib)
            vram_conc_cap = max(1, int(vram_free_after_weights // kv_per_stream_gib))
            spill_streams = max(0, min(req_conc, 256) - vram_conc_cap)

            vram_hit_pct = 100.0
            # Calibrated physical memory-bandwidth (decimal GB/s vs binary GiB -> * 1.07374) + realistic per-token latency
            GIB_TO_GB = 1.073741824
            if is_unified:
                # Calibrated directly against real Apple Silicon M4 (120 GB/s) MLX vs Metal GGUF measurements:
                # never violates physical unified-memory bandwidth!
                is_base_apple = vram_bw <= 160.0
                active_read_gb = (active_gib + (0.08 if active_b <= 3.0 else 0.14)) * GIB_TO_GB
                kv_read_gb = kv_read_gib * GIB_TO_GB
                desktop_margin = 0.93 if total_vram <= 24 else 0.96
                if profile == "standard":
                    eff_gpu_bw = vram_bw * (0.62 if not is_moe else 0.54)
                    t_kernel = (0.0046 if is_base_apple else 0.0030) if not is_moe else (0.0058 if is_base_apple else 0.0038)
                    mode_label = "兼容模式"
                else:
                    # Apple ecosystem best mode (auto KV compression + continuous batching)
                    q_bw_eff = 0.76 if q_key == "q4" else (0.72 if q_key == "q8" else 0.68)
                    eff_gpu_bw = vram_bw * (q_bw_eff if not is_moe else 0.65)
                    t_kernel = (0.0038 if is_base_apple else 0.0024) if not is_moe else (0.0048 if is_base_apple else 0.0032)
                    mode_label = "速度模式"
                t_weights = active_read_gb / max(eff_gpu_bw, 20.0)
                t_kv = kv_read_gb / max(vram_bw * 0.68, 20.0) + attn_pen
                single_tps = (1.0 / max(t_weights + t_kv + t_kernel, 0.0024)) * desktop_margin
            else:
                active_read_gb = (active_gib + (0.34 if is_moe else 0.05)) * GIB_TO_GB
                kv_read_gb = kv_read_gib * GIB_TO_GB
                eff_gpu_bw = vram_bw * (0.86 if not is_moe else 0.64)
                # Calibrated per-token CUDA dispatch latency across RTX 4090 / 3080 / 4070 / V100 / Mixed 28G
                base_k = 0.00090 if vram_bw >= 1300 else (0.00115 if vram_bw >= 800 else 0.00135)
                t_kernel = base_k if not is_moe else (base_k * 2.40)
                t_weights = active_read_gb / max(eff_gpu_bw, 20.0)
                t_kv = kv_read_gb / max(vram_bw * 0.78, 20.0) + attn_pen
                # Dense Volta kernels pay extra dispatch latency on small
                # models. Scale by the share of layers on Volta for mixed cards.
                # See workstation-measurements.md for the calibration sample.
                if not is_moe and q_key == "q4" and volta_share and profile in ("auto", "standard"):
                    t_kernel += 0.00165 * volta_share
                    t_weights *= 1 + 0.10 * volta_share
                # MTP/speculative boost on full-VRAM MoE (measured: 175.9 -> 193.3 avg / 216.1 peak on RTX 4090 48G)
                full_vram_spec = (1.0 + (spec["spec_mult"] - 1.0) * 0.34) if (is_moe and profile in ("auto", "cosmic_turbo")) else 1.0
                single_tps = (1.0 / max(t_weights + t_kv + t_kernel, 0.0020)) * full_vram_spec

                if profile == "cosmic_compress":
                    # On Volta sm_70, FP32-BLAS safe compression path runs ~0.78x of pure-VRAM native; ~0.97x on Ampere/Ada
                    single_tps *= (0.78 if gpu.get("volta_revive") else 0.97)
                    mode_label = "适中模式"
                elif profile == "cosmic_hyper":
                    if gpu.get("hyper_core") and not is_unified:
                        hyper_gain = 1.78 if (not is_moe and q_key in ("q2", "q4") and params_b <= 36) else (1.18 if is_moe else 1.15)
                        single_tps *= hyper_gain
                        mode_label = "极致模式"
                    else:
                        single_tps *= 1.05
                        mode_label = "极致模式 (需 V100 32G / 5090)"
                elif profile == "cosmic_universe":
                    single_tps *= 0.95
                    mode_label = "压缩模式"
                elif profile == "standard":
                    mode_label = "兼容模式"
                elif profile == "vllm":
                    single_tps *= (0.50 if gpu.get("volta_revive") else 1.04)
                    mode_label = "并发模式"
                elif profile == "cosmic_turbo":
                    # Volta sm_70 lacks native Ada/Ampere MTP CUDA-graph turbo kernel; cap pure-VRAM MTP uplift realistically
                    if gpu.get("volta_revive") and full_vram_spec > 1.0:
                        single_tps /= full_vram_spec
                    mode_label = "速度模式"
                else:
                    mode_label = "并发模式" if (req_conc >= 4 and not gpu.get("volta_revive")) else "速度模式"

            prefill_tps = (total_tflops * (24.0 if is_unified else 12.2) * (1.0 if not is_moe else 1.40)) / max(active_gib / 15.0, 0.35)
            if profile == "vllm":
                prefill_tps *= 1.12
            elif profile == "standard":
                prefill_tps *= 0.94
            prefill_tps /= (1.0 + 0.0016 * max(0, ctx_k - 16))

            kv_budget = vram_free_after_weights if (profile == "vllm" or is_unified) else (vram_free_after_weights + usable_ram * 0.25)
            max_conc = max(1, min(256, int(math.floor(kv_budget / kv_per_stream_gib))))
            loadable_ctx_k = min(spec["max_ctx_k"], max(4, int(kv_budget / max(kv_per_1k_gib, 0.005))))
            status = "ready"
            if is_unified:
                tier_label = "统一内存高速驻留 (Metal)"
            elif is_hetero:
                tier_label = "异构多卡联合纯显存驻留"
            elif spill_streams > 0 and req_conc > vram_conc_cap and profile != "vllm":
                tier_label = f"全显存 ({vram_conc_cap}路驻留·超并发KV溢出RAM)"
            else:
                tier_label = "全显存高速驻留"
        elif is_moe:
            desired_kv_vram = kv_per_stream_gib * min(req_conc, 6)
            vram_kv_alloc = min(desired_kv_vram, max(0.8, usable_vram - 2.2) * 0.40)
            vram_for_experts = max(0.5, usable_vram - min(2.2, usable_vram * 0.14) - vram_kv_alloc)
            cov = min(1.0, vram_for_experts / max(size_gib, 1.0))

            # Estimate the requested profile. Do not silently attribute
            # compressed-engine benchmarks to an explicit turbo selection.
            eff_mode_moe = profile
            if profile == "auto":
                if edition == "linux" and params_b >= 500 and ram_int >= 256:
                    eff_mode_moe = "cosmic_universe"
                elif cov >= 0.65 and not is_unified and not gpu.get("volta_revive"):
                    eff_mode_moe = "cosmic_turbo"
                elif not is_unified:
                    eff_mode_moe = "cosmic_compress"
                else:
                    eff_mode_moe = "cosmic_turbo"
            GIB_TO_GB = 1.073741824
            lru_factor = min(1.0, max(0.0, (cov - 0.04) / 0.12)) if (not is_unified and usable_vram >= 8.0) else 0.0
            if eff_mode_moe == "standard":
                # The reference is automatic layer placement, not --cpu-moe.
                # Shared weights stay on GPU. Cache misses become costlier
                # as the working set outgrows available VRAM.
                hit = min(0.95, 1.0 - (1.0 - cov) ** 1.25)
                vram_hit_pct = round(hit * 100.0, 1)
                ram_std = ram_eff * (0.44 + 0.74 * cov)
                gpu_bytes = active_gib * hit * GIB_TO_GB
                miss_bytes = active_gib * (1.0 - hit) * GIB_TO_GB
                t_gpu = gpu_bytes / max(vram_bw * 0.66, 10.0)
                t_miss = miss_bytes / max(ram_std, 4.0)
                t_pcie = (active_gib * 0.07 * (1.0 - hit) * GIB_TO_GB + 0.020) / pcie_eff
                kv_bw = (vram_bw * 0.48) if vram_kv_alloc >= kv_per_stream_gib else ram_eff
                t_kv = (kv_read_gib * 0.70 * GIB_TO_GB) / max(kv_bw, 6.0) + attn_pen
                single_tps = 1.0 / max(t_gpu + t_miss + t_pcie + t_kv + 0.0085, 0.0030)
                mode_label = "兼容模式 (静态分层)"
            elif eff_mode_moe in ("cosmic_compress", "cosmic_universe"):
                static_hit = min(0.95, 0.08 + 0.85 * (cov ** 0.72))
                # High active-param giant MoE (e.g. 235B-A22B, 671B-A37B) touches more distinct experts per token -> slightly lower LRU locality
                locality_scale = 0.86 if active_b >= 15.0 else 1.0
                strata_hit = min(0.93, (0.66 + 0.27 * (cov ** 0.46)) * locality_scale)
                hit = static_hit + lru_factor * max(0.0, strata_hit - static_hit)
                vram_hit_pct = round(hit * 100.0, 1)
                gpu_bytes = active_gib * hit * GIB_TO_GB
                miss_bytes = active_gib * (1.0 - hit) * GIB_TO_GB
                t_gpu = gpu_bytes / max(vram_bw * 0.64, 10.0)
                t_miss = miss_bytes / max(ram_eff * 1.14, 6.0)
                t_pcie = (active_gib * 0.08 * (1.0 - hit) * GIB_TO_GB + 0.022) / pcie_eff
                kv_bw = (vram_bw * 0.50) if vram_kv_alloc >= kv_per_stream_gib else ram_eff
                t_kv = (kv_read_gib * 0.70 * GIB_TO_GB) / max(kv_bw, 6.0) + attn_pen
                raw_tps = 1.0 / max(t_gpu + t_miss + t_pcie + t_kv + 0.0068, 0.0023)
                draft_bonus = {"q2": 0.68, "q4": 0.16, "q8": 0.13, "fp16": 0.06}.get(q_key, 0.16)
                single_tps = raw_tps * (1.0 + lru_factor * draft_bonus)
                mode_label = INFERENCE_MODES[eff_mode_moe]["short"] + " (动态热专家缓存)"
            else:
                hit = min(0.96, 0.16 + 0.82 * (cov ** 0.48))
                vram_hit_pct = round(hit * 100.0, 1)
                gpu_bytes = active_gib * hit * GIB_TO_GB
                miss_bytes = active_gib * (1.0 - hit) * GIB_TO_GB
                t_gpu = gpu_bytes / max(vram_bw * 0.70, 10.0)
                t_miss = miss_bytes / max(ram_eff * 1.08, 6.0)
                t_pcie = (active_gib * 0.06 * (1.0 - hit) * GIB_TO_GB + 0.020) / pcie_eff
                kv_bw = (vram_bw * 0.52) if vram_kv_alloc >= kv_per_stream_gib else ram_eff
                t_kv = (kv_read_gib * 0.68 * GIB_TO_GB) / max(kv_bw, 6.0) + attn_pen
                raw_tps = 1.0 / max(t_gpu + t_miss + t_pcie + t_kv + 0.0033, 0.0022)
                eff_spec = 1.0 + (spec["spec_mult"] - 1.0) * (0.44 + 0.72 * (hit ** 1.05))
                single_tps = raw_tps * eff_spec
                mode_label = "极致模式" if eff_mode_moe == "cosmic_hyper" else "速度模式"

            prefill_tps = (total_tflops * 7.8) * (0.38 + 0.62 * hit) * pcie_prefill_factor / (1.0 + 0.0018 * max(0, ctx_k - 16))
            max_conc = max(1, min(64, int(math.floor(kv_total_pool_budget / kv_per_stream_gib))))
            loadable_ctx_k = min(spec["max_ctx_k"], max(4, int(kv_total_pool_budget / max(kv_per_1k_gib, 0.005))))
            status = "ready" if single_tps >= 12 else ("playable" if single_tps >= 4 else "slow")
            tier_label = f"显存+内存联合 ({vram_hit_pct:.0f}% 显存命中)"
        else:
            GIB_TO_GB = 1.073741824
            reserve = max(2.0, kv_per_stream_gib * 0.9 + 1.4)
            gpu_frac = min(1.0, (usable_vram - min(kv_per_stream_gib * 0.5, usable_vram * 0.35)) / max(size_gib, 1.0)) if size_gib <= usable_vram else max(0.05, min(0.84, (usable_vram - reserve) / max(size_gib, 1.0)))
            vram_hit_pct = round(gpu_frac * 100.0, 1)
            t_gpu = (active_gib * gpu_frac * GIB_TO_GB) / max(vram_bw * 0.76, 10.0)
            t_cpu = (active_gib * (1.0 - gpu_frac) * GIB_TO_GB) / max(ram_eff * 0.92, 5.0)
            t_pcie = (active_gib * 0.14 * (1.0 - gpu_frac) * GIB_TO_GB + (0.025 if gpu_frac < 0.99 else 0.0)) / pcie_eff
            kv_bw = (vram_bw * 0.48) if (size_gib + kv_per_stream_gib * 0.5 <= usable_vram) else max(ram_eff * 0.9, 6.0)
            t_kv = (kv_read_gib * 0.85 * GIB_TO_GB) / max(kv_bw, 6.0) + attn_pen * 1.25
            single_tps = 1.0 / max(t_gpu + t_cpu + t_pcie + t_kv + 0.004, 0.002)
            if profile == "cosmic_compress":
                single_tps *= 0.97
                mode_label = "适中模式"
            elif profile == "cosmic_turbo":
                single_tps *= 1.02
                mode_label = "速度模式"
            elif profile == "cosmic_universe":
                mode_label = "压缩模式"
            elif profile == "standard":
                single_tps *= 0.94
                mode_label = "兼容模式"
            elif profile == "cosmic_hyper":
                mode_label = "极致模式"
            elif profile == "vllm":
                mode_label = "并发模式"
            else:
                mode_label = "适中模式" if size_gib > usable_vram else "速度模式"
            prefill_tps = total_tflops * (5.2 if size_gib <= usable_vram else 3.8 * gpu_frac) * pcie_prefill_factor / (1.0 + 0.0022 * max(0, ctx_k - 16))
            max_conc = max(1, min(32, int(math.floor(kv_total_pool_budget / kv_per_stream_gib))))
            loadable_ctx_k = min(spec["max_ctx_k"], max(2, int(kv_total_pool_budget / max(kv_per_1k_gib, 0.005))))
            status = "ready" if (size_gib <= usable_vram and single_tps >= 12) else ("playable" if single_tps >= 4 else "slow")
            if size_gib <= usable_vram:
                tier_label = "全权重显存 · 长文本KV溢出RAM"
            else:
                tier_label = f"稠密内存混跑 ({vram_hit_pct:.0f}% 显存)"

        if status != "insufficient":
            eff_c = min(req_conc, max_conc)
            ram_bound = vram_hit_pct < 99.0 or (size_gib + kv_per_stream_gib * eff_c > usable_vram)
            if profile == "vllm" and not ram_bound:
                step_eff = 0.88
                max_gain = 28.0
            elif profile == "standard":
                step_eff = 0.28 if ram_bound else 0.58
                max_gain = 12.0
            else:
                step_eff = 0.38 if ram_bound else 0.74
                max_gain = 16.0
            batch_efficiency = 1.0 + (eff_c - 1) * step_eff
            batch_gain = min(batch_efficiency, 1.0 + max_gain * (1.0 - math.exp(-(eff_c - 1) / 14.0)))
            total_conc_tps = single_tps * batch_gain
            conc_per_user_tps = total_conc_tps / max(eff_c, 1)

        return {
            "ctx_k": ctx_k,
            "size_gib": size_gib,
            "status": status,
            "tier_label": tier_label,
            "mode_label": mode_label,
            "decode_tps": round(single_tps, 1),
            "prefill_tps": round(prefill_tps, 0),
            "max_concurrency": max_conc,
            "concurrent_per_user_tps": round(conc_per_user_tps, 1),
            "total_concurrent_tps": round(total_conc_tps, 1),
            "max_context_k": loadable_ctx_k,
            "kv_cache_gib": round(kv_per_stream_gib, 2),
            "kv_active_total_gib": kv_active_total_gib,
            "vram_hit_pct": vram_hit_pct,
        }

    rows: list[dict[str, Any]] = []
    max_deployable_b = 0.0
    peak_tps = 0.0
    peak_total_tps = 0.0

    for spec in MODEL_SPECS:
        is_moe = bool(spec["is_moe"])
        if arch_f == "dense" and is_moe:
            continue
        if arch_f == "moe" and not is_moe:
            continue

        params_b = float(spec["params_b"])
        active_b = float(spec["active_b"])
        size_gib = weight_gib(spec)

        fits_storage, load_seconds, storage_note = storage(size_gib)
        reference = _REFERENCE_WEIGHTS.get((spec["id"], q_key))

        min_k = int(spec.get("min_ctx_k", 8))
        mid_k = int(spec.get("mid_ctx_k", 32))
        native_max_k = int(spec.get("max_ctx_k", 128))

        e_min = _eval_at_ctx(spec, min_k)
        e_mid = _eval_at_ctx(spec, mid_k)
        # For "max", evaluate at the maximum context the model & hardware pool can actually load (up to native_max_k)
        real_max_k = max(min_k, min(native_max_k, e_min["max_context_k"] or native_max_k))
        e_max = _eval_at_ctx(spec, real_max_k)

        if ctx_tier == "min":
            cur = e_min
        elif ctx_tier == "mid":
            cur = e_mid
        elif ctx_tier == "max":
            cur = e_max
        else:
            cur = _eval_at_ctx(spec, custom_ctx_k)

        if fits_storage and req_conc <= cur["max_concurrency"] and cur["status"] in ("ready", "playable"):
            if params_b > max_deployable_b:
                max_deployable_b = params_b
            if cur["decode_tps"] > peak_tps:
                peak_tps = cur["decode_tps"]
            if cur["total_concurrent_tps"] > peak_total_tps:
                peak_total_tps = cur["total_concurrent_tps"]

        rows.append({
            "id": spec["id"],
            "name": spec["name"],
            "example": reference[0] if reference else spec["example"],
            "weight_source": "file" if reference else "estimate",
            "reference_bytes": reference[1] if reference else None,
            "fits_storage": fits_storage,
            "fits_concurrency": req_conc <= cur["max_concurrency"],
            "repo_id": "" if reference and spec["id"] == "m-27b" else spec.get("repo_id", ""),
            "params_b": params_b,
            "active_b": active_b,
            "size_gib": round(size_gib, 2),
            "is_moe": is_moe,
            "native_max_ctx_k": native_max_k,
            "applied_ctx_k": cur["ctx_k"],
            "status": cur["status"],
            "tier_label": cur["tier_label"],
            "mode_label": cur["mode_label"],
            "decode_tps": cur["decode_tps"],
            "prefill_tps": cur["prefill_tps"],
            "max_concurrency": cur["max_concurrency"],
            "requested_concurrency": req_conc,
            "concurrent_per_user_tps": cur["concurrent_per_user_tps"],
            "total_concurrent_tps": cur["total_concurrent_tps"],
            "max_context_k": cur["max_context_k"],
            "kv_cache_gib": cur["kv_cache_gib"],
            "kv_active_total_gib": cur["kv_active_total_gib"],
            "vram_hit_pct": cur["vram_hit_pct"],
            "unlock_applied": effective_unlock,
            "load_seconds": load_seconds,
            "storage_note": storage_note,
            "context_tiers": {
                "min": {"ctx_k": e_min["ctx_k"], "decode_tps": e_min["decode_tps"], "status": e_min["status"]},
                "mid": {"ctx_k": e_mid["ctx_k"], "decode_tps": e_mid["decode_tps"], "status": e_mid["status"]},
                "max": {"ctx_k": e_max["ctx_k"], "decode_tps": e_max["decode_tps"], "status": e_max["status"]},
            },
        })

    # Continuous hardware ceiling estimates (for any arbitrary custom B size)
    bpp = float(q_info["bytes_per_param"])
    max_vram_only_b = round(max(0.0, (usable_vram - 0.8) / max(bpp, 0.1)), 1)
    max_pool_b = round(max(0.0, (unified_pool - 1.0) / max(bpp, 0.1)), 1)

    custom_result: dict[str, Any] | None = None
    if custom_params_b is not None:
        try:
            cpb = float(custom_params_b)
        except Exception:
            cpb = 0.0
        if cpb > 0:
            cpb = round(max(0.1, min(cpb, 5000.0)), 2)
            c_moe = bool(custom_is_moe)
            if c_moe:
                if custom_active_b is not None and float(custom_active_b) > 0:
                    cab = round(max(0.1, min(float(custom_active_b), cpb)), 2)
                else:
                    # Realistic default sparse activation ratio (~10% for <=100B, smoothly tapering for giant MoE)
                    cab = round(max(0.4, min(cpb * 0.5, (cpb ** 0.72) * 0.42)), 1)
                c_kv_mb = round(max(24.0, min(640.0, 32.0 * (cpb ** 0.36))), 1)
                c_max_ctx = 256 if cpb >= 14 else 128
                c_mid_ctx = 64 if cpb >= 14 else 32
                c_spec_mult = 1.24
            else:
                cab = cpb
                c_kv_mb = round(max(24.0, min(640.0, 48.0 * (cpb ** 0.42))), 1)
                c_max_ctx = 128 if cpb >= 7 else 64
                c_mid_ctx = 32
                c_spec_mult = 1.0

            c_spec = {
                "id": "custom",
                "name": f"自定义 {cpb:g}B {'MoE' if c_moe else '稠密'} 模型",
                "example": f"{cpb:g}B · {'激活 ' + str(cab) + 'B MoE' if c_moe else '全参稠密 Dense'}",
                "repo_id": "",
                "params_b": cpb,
                "active_b": cab,
                "is_moe": c_moe,
                "min_ctx_k": 8,
                "mid_ctx_k": c_mid_ctx,
                "max_ctx_k": c_max_ctx,
                "kv_mb_per_1k_fp16": c_kv_mb,
                "spec_mult": c_spec_mult,
            }
            c_size = weight_gib(c_spec)
            c_fits_storage, c_load_s, c_storage_note = storage(c_size)

            ce_min = _eval_at_ctx(c_spec, 8)
            ce_mid = _eval_at_ctx(c_spec, c_mid_ctx)
            c_real_max_k = max(8, min(c_max_ctx, ce_min["max_context_k"] or c_max_ctx))
            ce_max = _eval_at_ctx(c_spec, c_real_max_k)
            c_cur = ce_min if ctx_tier == "min" else (ce_mid if ctx_tier == "mid" else (ce_max if ctx_tier == "max" else _eval_at_ctx(c_spec, custom_ctx_k)))

            shortfall_gib = round(max(0.0, (c_size + c_cur["kv_cache_gib"]) - (usable_vram if mode_req == "vllm" else unified_pool)), 1)
            if c_cur["status"] == "insufficient":
                if mode_req == "vllm":
                    verdict = (
                        f"并发模式（Cosmic 并发推理核）要求权重+KV 完整装入显存/统一内存（需 {round(c_size + c_cur['kv_cache_gib'], 1)} GiB > 可用 {round(usable_vram, 1)} GiB）。"
                        f"当前纯装最高约 {max_vram_only_b:g}B；切换压缩模式/适中模式可利用系统内存混跑最高约 {max_pool_b:g}B。"
                    )
                else:
                    verdict = (
                        f"内存与显存总量不足：{cpb:g}B ({q_key.upper()}) 需约 {round(c_size + c_cur['kv_cache_gib'], 1)} GiB，"
                        f"超出当前统一算力池 {round(unified_pool, 1)} GiB（还差约 {shortfall_gib} GiB）。"
                        f"当前硬件最高可部署约 {max_pool_b:g}B（全显存最高约 {max_vram_only_b:g}B）。"
                    )
            elif not c_fits_storage:
                verdict = c_storage_note
            elif c_cur["max_concurrency"] < req_conc:
                verdict = f"目标 {req_conc} 路超出容量，当前上下文估计可容纳 {c_cur['max_concurrency']} 路。"
            else:
                verdict = (f"权重约 {c_size:.2f} GiB，每路 KV 约 {c_cur['kv_cache_gib']} GiB。"
                           f"单路解码估计 {c_cur['decode_tps']} tok/s，实际速度随模型和分层变化。")

            custom_result = {
                "params_b": cpb,
                "active_b": cab,
                "is_moe": c_moe,
                "size_gib": round(c_size, 2),
                "weight_source": "manual" if custom_weight_gib is not None else "estimate",
                "fits_storage": c_fits_storage,
                "fits_concurrency": req_conc <= c_cur["max_concurrency"],
                "native_max_ctx_k": c_max_ctx,
                "applied_ctx_k": c_cur["ctx_k"],
                "status": c_cur["status"],
                "tier_label": c_cur["tier_label"],
                "mode_label": c_cur["mode_label"],
                "decode_tps": c_cur["decode_tps"],
                "prefill_tps": c_cur["prefill_tps"],
                "max_concurrency": c_cur["max_concurrency"],
                "requested_concurrency": req_conc,
                "concurrent_per_user_tps": c_cur["concurrent_per_user_tps"],
                "total_concurrent_tps": c_cur["total_concurrent_tps"],
                "max_context_k": c_cur["max_context_k"],
                "kv_cache_gib": c_cur["kv_cache_gib"],
                "vram_hit_pct": c_cur["vram_hit_pct"],
                "load_seconds": c_load_s,
                "storage_note": c_storage_note,
                "shortfall_gib": shortfall_gib,
                "verdict": verdict,
                "context_tiers": {
                    "min": {"ctx_k": ce_min["ctx_k"], "decode_tps": ce_min["decode_tps"], "status": ce_min["status"]},
                    "mid": {"ctx_k": ce_mid["ctx_k"], "decode_tps": ce_mid["decode_tps"], "status": ce_mid["status"]},
                    "max": {"ctx_k": ce_max["ctx_k"], "decode_tps": ce_max["decode_tps"], "status": ce_max["status"]},
                },
            }

    return {
        "inputs": {
            "gpu_model": gpu_model,
            "gpu_name": gpu_display_name,
            "gpu_note": gpu.get("note", ""),
            "gpu_count": gcnt + sum(c for _, _, c in extra_entries),
            "is_heterogeneous": is_hetero,
            "extra_gpus": [{"gpu_model": ek, "gpu_name": ep["name"], "gpu_count": ec} for ek, ep, ec in extra_entries],
            "total_vram_gib": total_vram,
            "ram_gb": ram_int,
            "pcie_gen": pcie_int,
            "ram_gen": ram_gen,
            "ram_channels": ch_int,
            "ssd_gb": ssd_int,
            "hdd_gb": hdd_int,
            "quant_level": q_key,
            "concurrency": req_conc,
            "context_k": custom_ctx_k,
            "context_tier": ctx_tier,
            "linux_gpu_unlock": effective_unlock,
            "gpu_supports_unlock": gpu_supports_unlock,
            "arch_filter": arch_f,
            "inference_mode": mode_req,
            "custom_params_b": custom_result["params_b"] if custom_result else None,
            "custom_is_moe": bool(custom_is_moe),
            "custom_active_b": custom_result["active_b"] if custom_result else None,
        },
        "summary": {
            "unified_pool_gib": round(unified_pool, 1),
            "max_deployable_b": max_deployable_b,
            "max_vram_only_b": max_vram_only_b,
            "max_pool_b": max_pool_b,
            "peak_tps": round(peak_tps, 1),
            "peak_total_tps": round(peak_total_tps, 1),
            "vram_bw_gbs": round(vram_bw, 0),
            "ram_bw_gbs": ram_bw,
            "ram_eff_gbs": round(ram_eff, 1),
            "pcie_bw_gbs": pcie_bw,
            "pcie_eff_gbs": pcie_eff,
            "mode_note": INFERENCE_MODES[mode_req]["note"],
            "pcie_effect_note": (
                f"Apple 统一内存直连 ({int(vram_bw)} GB/s) · 零 PCIe 拷贝开销，GPU 与 CPU 共享高带宽统一内存池"
                if is_unified
                else f"PCIe {pcie_int}.0 实效 {pcie_eff} GB/s · 影响超大模型显存↔内存专家搬运、多卡互联缩放及 NVMe 加载耗时"
            ),
            "unlock_effect_note": "GPU Unlock 未计入估算，实际收益需同机对照" if gpu_supports_unlock else "",
        },
        "custom_model": custom_result,
        "models": rows,
        "catalog": {
            "gpus": [
                {
                    "id": k,
                    "name": v["name"],
                    "group": v["group"],
                    "vram_gib": v["vram_gib"],
                    "bw_gbs": v["bw_gbs"],
                    "gpu_unlock": bool(v.get("gpu_unlock")),
                    "unified_memory": bool(v.get("unified_memory")),
                    "note": v.get("note", ""),
                }
                for k, v in GPU_PROFILES.items()
            ],
            "quants": [{"id": k, "label": v["label"]} for k, v in QUANT_MULTIPLIERS.items()],
            "modes": [{"id": k, "label": v["label"], "short": v["short"], "display_name": v["display_name"], "note": v["note"]} for k, v in INFERENCE_MODES.items()],
        },
    }
