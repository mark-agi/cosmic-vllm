from __future__ import annotations

import math
from typing import Any

# Full GPU catalog directly aligned with CosmicAGI official price sheet & inventory (44 GPUs)
GPU_PROFILES: dict[str, dict[str, Any]] = {
    # --- Consumer & High-VRAM Custom Workstation GPUs ---
    "rtx_2080ti_11g": {"name": "RTX 2080 Ti 11G", "group": "消费级 / 魔改大显存", "vram_gib": 11, "bw_gbs": 616, "tflops": 107, "gpu_unlock": True, "note": "Turing 架构，支持 Linux GPU Unlock 提升长文本首字算力"},
    "rtx_2080ti_22g": {"name": "RTX 2080 Ti 22G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 22, "bw_gbs": 616, "tflops": 107, "gpu_unlock": True, "note": "22G 大显存扩容版，支持 Linux GPU Unlock"},
    "rtx_3060_12g": {"name": "RTX 3060 12G", "group": "消费级 / 魔改大显存", "vram_gib": 12, "bw_gbs": 360, "tflops": 51, "gpu_unlock": True},
    "rtx_3070_8g": {"name": "RTX 3070 8G", "group": "消费级 / 魔改大显存", "vram_gib": 8, "bw_gbs": 448, "tflops": 81, "gpu_unlock": True},
    "rtx_3080_10g": {"name": "RTX 3080 10G", "group": "消费级 / 魔改大显存", "vram_gib": 10, "bw_gbs": 760, "tflops": 119, "gpu_unlock": True},
    "rtx_3080_20g": {"name": "RTX 3080 20G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 20, "bw_gbs": 760, "tflops": 119, "gpu_unlock": True, "note": "Ampere 架构 GA102，Stable 级支持 Linux GPU Unlock（Prefill +38%）"},
    "rtx_3090_24g": {"name": "RTX 3090 24G", "group": "消费级 / 魔改大显存", "vram_gib": 24, "bw_gbs": 936, "tflops": 142, "gpu_unlock": True, "note": "Ampere 架构 GA102，Stable 级支持 Linux GPU Unlock（Prefill +38%）"},
    "rtx_4060ti_16g": {"name": "RTX 4060 Ti 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 288, "tflops": 88, "gpu_unlock": True},
    "rtx_4070_12g": {"name": "RTX 4070 12G", "group": "消费级 / 魔改大显存", "vram_gib": 12, "bw_gbs": 504, "tflops": 116, "gpu_unlock": True},
    "rtx_4070ti_16g": {"name": "RTX 4070 Ti 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 672, "tflops": 176, "gpu_unlock": True},
    "rtx_4080_16g": {"name": "RTX 4080 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 717, "tflops": 195, "gpu_unlock": True},
    "rtx_4080s_16g": {"name": "RTX 4080 SUPER 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 736, "tflops": 209, "gpu_unlock": True},
    "rtx_4080_32g": {"name": "RTX 4080 32G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 32, "bw_gbs": 717, "tflops": 195, "gpu_unlock": True},
    "rtx_4080s_32g": {"name": "RTX 4080 SUPER 32G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 32, "bw_gbs": 736, "tflops": 209, "gpu_unlock": True},
    "rtx_4090_24g": {"name": "RTX 4090 24G", "group": "消费级 / 魔改大显存", "vram_gib": 24, "bw_gbs": 1008, "tflops": 330, "gpu_unlock": True},
    "rtx_4090d_24g": {"name": "RTX 4090D 24G", "group": "消费级 / 魔改大显存", "vram_gib": 24, "bw_gbs": 1008, "tflops": 295, "gpu_unlock": True},
    "rtx_4090_48g": {"name": "RTX 4090 48G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 48, "bw_gbs": 1008, "tflops": 330, "gpu_unlock": True, "note": "48G 扩容版，支持 Linux GPU Unlock 提升长文本 Prefill 速度"},
    "rtx_4090d_48g": {"name": "RTX 4090D 48G (魔改)", "group": "消费级 / 魔改大显存", "vram_gib": 48, "bw_gbs": 1008, "tflops": 295, "gpu_unlock": True},
    "rtx_5060ti_16g": {"name": "RTX 5060 Ti 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 448, "tflops": 120, "gpu_unlock": False, "note": "Blackwell 架构原生已全速解锁，无需 GPU Unlock"},
    "rtx_5070ti_16g": {"name": "RTX 5070 Ti 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 896, "tflops": 220, "gpu_unlock": False, "note": "Blackwell 架构原生已全速解锁，无需 GPU Unlock"},
    "rtx_5080_16g": {"name": "RTX 5080 16G", "group": "消费级 / 魔改大显存", "vram_gib": 16, "bw_gbs": 960, "tflops": 270, "gpu_unlock": False, "note": "Blackwell 架构原生已全速解锁，无需 GPU Unlock"},
    "rtx_5090dv2_24g": {"name": "RTX 5090D v2 24G", "group": "消费级 / 魔改大显存", "vram_gib": 24, "bw_gbs": 1344, "tflops": 360, "gpu_unlock": False, "note": "Blackwell 架构原生支持 FP4/BF16，无需 GPU Unlock"},
    "rtx_5090_32g": {"name": "RTX 5090 32G", "group": "消费级 / 魔改大显存", "vram_gib": 32, "bw_gbs": 1792, "tflops": 419, "gpu_unlock": False, "note": "Blackwell 架构原生已全速解锁，无需 GPU Unlock"},
    # --- Enterprise & Data Center GPUs ---
    "tesla_t4_16g": {"name": "Tesla T4 16G", "group": "数据中心 / 企业级", "vram_gib": 16, "bw_gbs": 320, "tflops": 65, "gpu_unlock": False, "note": "Turing 数据中心卡，不支持 BF16 / FlashAttention-2"},
    "tesla_p100_16g": {"name": "Tesla P100 16G", "group": "数据中心 / 企业级", "vram_gib": 16, "bw_gbs": 732, "tflops": 21, "gpu_unlock": False, "note": "Pascal 架构不支持 BF16 / FlashAttention-2，推荐 FP16"},
    "tesla_p40_24g": {"name": "Tesla P40 24G", "group": "数据中心 / 企业级", "vram_gib": 24, "bw_gbs": 346, "tflops": 47, "gpu_unlock": False, "note": "Pascal 架构无 Tensor Core 且不支持 BF16 / FlashAttention-2"},
    "v100_16g": {"name": "Tesla V100 16G (PCIe)", "group": "数据中心 / 企业级", "vram_gib": 16, "bw_gbs": 900, "tflops": 112, "gpu_unlock": False, "note": "Volta 架构不支持 BF16 / FlashAttention-2，推荐 FP16（企业卡无需 GPU Unlock）"},
    "v100_32g": {"name": "Tesla V100 32G (PCIe)", "group": "数据中心 / 企业级", "vram_gib": 32, "bw_gbs": 900, "tflops": 112, "gpu_unlock": False, "note": "Volta 架构不支持 BF16 / FlashAttention-2，推荐 FP16（企业卡无需 GPU Unlock）"},
    "v100_sxm2_16g": {"name": "Tesla V100 SXM2 16G (NVLink)", "group": "数据中心 / 企业级", "vram_gib": 16, "bw_gbs": 900, "tflops": 125, "gpu_unlock": False, "note": "Volta 架构不支持 BF16 / FlashAttention-2，推荐 FP16（支持 NVLink 互联）"},
    "v100_sxm2_32g": {"name": "Tesla V100 SXM2 32G (NVLink)", "group": "数据中心 / 企业级", "vram_gib": 32, "bw_gbs": 900, "tflops": 125, "gpu_unlock": False, "note": "Volta 架构不支持 BF16 / FlashAttention-2，推荐 FP16；企业卡无需 GPU Unlock"},
    "a10_24g": {"name": "NVIDIA A10 24G", "group": "数据中心 / 企业级", "vram_gib": 24, "bw_gbs": 600, "tflops": 125, "gpu_unlock": False},
    "l4_24g": {"name": "NVIDIA L4 24G", "group": "数据中心 / 企业级", "vram_gib": 24, "bw_gbs": 300, "tflops": 121, "gpu_unlock": False},
    "l20_48g": {"name": "NVIDIA L20 48G", "group": "数据中心 / 企业级", "vram_gib": 48, "bw_gbs": 864, "tflops": 119, "gpu_unlock": False},
    "l40_48g": {"name": "NVIDIA L40 48G", "group": "数据中心 / 企业级", "vram_gib": 48, "bw_gbs": 864, "tflops": 181, "gpu_unlock": False},
    "l40s_48g": {"name": "NVIDIA L40S 48G", "group": "数据中心 / 企业级", "vram_gib": 48, "bw_gbs": 864, "tflops": 362, "gpu_unlock": False},
    "rtx_6000_ada_48g": {"name": "RTX 6000 Ada 48G", "group": "数据中心 / 企业级", "vram_gib": 48, "bw_gbs": 960, "tflops": 364, "gpu_unlock": False},
    "a100_40g": {"name": "NVIDIA A100 40G", "group": "数据中心 / 企业级", "vram_gib": 40, "bw_gbs": 1555, "tflops": 312, "gpu_unlock": False, "note": "Ampere 数据中心卡，原生支持 BF16 / FlashAttention-2"},
    "a100_80g": {"name": "NVIDIA A100 80G", "group": "数据中心 / 企业级", "vram_gib": 80, "bw_gbs": 2039, "tflops": 312, "gpu_unlock": False, "note": "Ampere 80G HBM2e，原生支持 BF16 / FlashAttention-2"},
    "h20_96g": {"name": "NVIDIA H20 96G", "group": "数据中心 / 企业级", "vram_gib": 96, "bw_gbs": 4000, "tflops": 148, "gpu_unlock": False},
    "h20_141g": {"name": "NVIDIA H20 141G", "group": "数据中心 / 企业级", "vram_gib": 141, "bw_gbs": 4800, "tflops": 148, "gpu_unlock": False},
    "h100_80g": {"name": "NVIDIA H100 80G", "group": "数据中心 / 企业级", "vram_gib": 80, "bw_gbs": 3350, "tflops": 989, "gpu_unlock": False},
    "h800_80g": {"name": "NVIDIA H800 80G", "group": "数据中心 / 企业级", "vram_gib": 80, "bw_gbs": 3350, "tflops": 989, "gpu_unlock": False},
    "h200_141g": {"name": "NVIDIA H200 141G", "group": "数据中心 / 企业级", "vram_gib": 141, "bw_gbs": 4800, "tflops": 989, "gpu_unlock": False},
    "b200_192g": {"name": "NVIDIA B200 192G", "group": "数据中心 / 企业级", "vram_gib": 192, "bw_gbs": 8000, "tflops": 2250, "gpu_unlock": False},
}

QUANT_MULTIPLIERS: dict[str, dict[str, Any]] = {
    "q4": {"label": "Q4 高压缩 (4-bit)", "bytes_per_param": 0.56, "kv_bytes_per_tok_factor": 0.40},
    "q8": {"label": "Q8 均衡精度 (8-bit)", "bytes_per_param": 1.06, "kv_bytes_per_tok_factor": 0.58},
    "fp16": {"label": "FP16 原生无损 (16-bit)", "bytes_per_param": 2.04, "kv_bytes_per_tok_factor": 1.00},
}

# Strictly ascending model parameter catalog from 0.5B all the way to 3000B
MODEL_SPECS: list[dict[str, Any]] = [
    {"id": "m-0.5b", "name": "0.5B 轻量级模型", "example": "Qwen2.5-0.5B", "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "params_b": 0.5, "active_b": 0.5, "is_moe": False, "min_ctx_k": 4, "mid_ctx_k": 16, "max_ctx_k": 32, "kv_mb_per_1k_fp16": 24, "spec_mult": 1.0},
    {"id": "m-1.5b", "name": "1.5B 端侧模型", "example": "Qwen2.5-1.5B", "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "params_b": 1.5, "active_b": 1.5, "is_moe": False, "min_ctx_k": 4, "mid_ctx_k": 16, "max_ctx_k": 32, "kv_mb_per_1k_fp16": 48, "spec_mult": 1.0},
    {"id": "m-3b", "name": "3B 轻量稠密模型", "example": "Qwen2.5-3B / Llama-3.2-3B", "repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF", "params_b": 3.0, "active_b": 3.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 64, "kv_mb_per_1k_fp16": 72, "spec_mult": 1.0},
    {"id": "m-8b", "name": "8B 通用主力模型", "example": "Qwen3-8B / Llama-3.1-8B", "repo_id": "unsloth/Qwen3-8B-GGUF", "params_b": 8.0, "active_b": 8.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 128, "spec_mult": 1.0},
    {"id": "m-14b", "name": "14B 高密推理模型", "example": "Qwen3-14B", "repo_id": "unsloth/Qwen3-14B-GGUF", "params_b": 14.0, "active_b": 14.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 160, "spec_mult": 1.0},
    {"id": "m-27b", "name": "27B 稠密专业模型", "example": "Qwen3.8-27B / Gemma-27B", "repo_id": "unsloth/Qwen3.8-27B-GGUF", "params_b": 27.0, "active_b": 27.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 200, "spec_mult": 1.0},
    {"id": "m-32b", "name": "32B 旗舰稠密模型", "example": "Qwen3-32B / QwQ-32B", "repo_id": "unsloth/Qwen3-32B-GGUF", "params_b": 32.0, "active_b": 32.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 240, "spec_mult": 1.0},
    {"id": "m-35b-moe", "name": "35B MoE 稀疏极速模型", "example": "Qwen3.6-35B-A3B", "repo_id": "unsloth/Qwen3.6-35B-A3B-GGUF", "params_b": 35.0, "active_b": 3.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 110, "spec_mult": 2.35},
    {"id": "m-72b", "name": "72B 大型稠密模型", "example": "Qwen2.5-72B / Llama-3.3-70B", "repo_id": "Qwen/Qwen2.5-72B-Instruct-GGUF", "params_b": 72.0, "active_b": 72.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 320, "spec_mult": 1.0},
    {"id": "m-125b-moe", "name": "125B MoE 百亿旗舰模型", "example": "Qwen3.8-Flash-Next 125B", "repo_id": "unsloth/Qwen3.8-Flash-Next-GGUF", "params_b": 125.0, "active_b": 4.2, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 160, "spec_mult": 2.1},
    {"id": "m-235b-moe", "name": "235B MoE 大型稀疏模型", "example": "Qwen3-235B-A22B", "repo_id": "unsloth/Qwen3-235B-A22B-GGUF", "params_b": 235.0, "active_b": 22.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 260, "spec_mult": 1.4},
    {"id": "m-405b", "name": "405B 超大稠密模型", "example": "Llama-3.1-405B", "repo_id": "bartowski/Meta-Llama-3.1-405B-Instruct-GGUF", "params_b": 405.0, "active_b": 405.0, "is_moe": False, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 504, "spec_mult": 1.0},
    {"id": "m-500b-moe", "name": "500B MoE 超旗舰稀疏模型", "example": "DeepSeek-V4.1-Flash 500B", "repo_id": "unsloth/DeepSeek-R1-0528-GGUF", "params_b": 500.0, "active_b": 16.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 220, "spec_mult": 1.75},
    {"id": "m-671b-moe", "name": "671B MoE 满血旗舰模型", "example": "DeepSeek-R1 / V3 671B", "repo_id": "unsloth/DeepSeek-R1-0528-GGUF", "params_b": 671.0, "active_b": 37.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 32, "max_ctx_k": 128, "kv_mb_per_1k_fp16": 240, "spec_mult": 1.45},
    {"id": "m-1000b-moe", "name": "1000B (1T) 万亿级稀疏模型", "example": "1T-A45B Frontier MoE", "repo_id": "", "params_b": 1000.0, "active_b": 45.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 320, "spec_mult": 1.35},
    {"id": "m-1500b-moe", "name": "1500B (1.5T) 超巨型稀疏模型", "example": "1.5T-A60B MoE", "repo_id": "", "params_b": 1500.0, "active_b": 60.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 384, "spec_mult": 1.3},
    {"id": "m-2000b-moe", "name": "2000B (2T) 集群稀疏模型", "example": "2T-A80B MoE", "repo_id": "", "params_b": 2000.0, "active_b": 80.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 448, "spec_mult": 1.25},
    {"id": "m-2600b-moe", "name": "2600B (2.6T) 前沿超大模型", "example": "2.6T-A96B MoE", "repo_id": "", "params_b": 2600.0, "active_b": 96.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 512, "spec_mult": 1.2},
    {"id": "m-3000b-moe", "name": "3000B (3T) 极限参数架构", "example": "3T-A110B MoE", "repo_id": "", "params_b": 3000.0, "active_b": 110.0, "is_moe": True, "min_ctx_k": 8, "mid_ctx_k": 64, "max_ctx_k": 256, "kv_mb_per_1k_fp16": 576, "spec_mult": 1.18},
]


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
) -> dict[str, Any]:
    gpu = GPU_PROFILES.get(gpu_model, GPU_PROFILES["rtx_3080_20g"])
    gcnt = max(1, min(int(gpu_count), 64))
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

    ram_bw = _ram_bandwidth_gbs(ram_gen, ch_int)
    ram_eff = max(6.0, round(ram_bw * 0.72, 1))
    pcie_bw = _pcie_bandwidth_gbs(pcie_int)
    pcie_eff = max(6.0, min(ram_eff, pcie_bw * 0.85))

    total_vram = gpu["vram_gib"] * gcnt
    usable_vram = max(2.0, total_vram - min(2.0 * gcnt, total_vram * 0.14))
    usable_ram = max(4.0, ram_int - min(10.0, ram_int * 0.12))
    unified_pool = total_vram + usable_ram
    vram_bw = gpu["bw_gbs"] * (1.0 + 0.80 * (gcnt - 1))
    gpu_supports_unlock = bool(gpu.get("gpu_unlock"))
    effective_unlock = bool(linux_gpu_unlock and gpu_supports_unlock)
    prefill_boost = 1.38 if effective_unlock else 1.0
    usable_ssd = max(0.0, ssd_int - 60.0)

    def _eval_at_ctx(spec: dict[str, Any], target_ctx_k: int) -> dict[str, Any]:
        params_b = float(spec["params_b"])
        active_b = float(spec["active_b"])
        is_moe = bool(spec["is_moe"])
        size_gib = round(params_b * q_info["bytes_per_param"], 1)
        active_gib = max(0.25, active_b * q_info["bytes_per_param"])
        ctx_k = max(2, min(int(target_ctx_k), int(spec["max_ctx_k"])))

        kv_per_1k_gib = (spec["kv_mb_per_1k_fp16"] * q_info["kv_bytes_per_tok_factor"]) / 1024.0
        kv_per_stream_gib = max(0.05, kv_per_1k_gib * ctx_k)
        kv_total_pool_budget = max(0.3, unified_pool - size_gib)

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

        # Realistic FlashAttention-2 long-context overhead (sublinear attention overhead + KV bandwidth)
        attn_pen = 0.000045 * max(0, ctx_k - 8) / (1.0 + 0.0025 * max(0, ctx_k - 8))

        if size_gib + kv_per_stream_gib <= usable_vram:
            vram_free_after_weights = max(0.2, usable_vram - size_gib)
            vram_conc_cap = max(1, int(vram_free_after_weights // kv_per_stream_gib))
            spill_streams = max(0, min(req_conc, 256) - vram_conc_cap)

            vram_hit_pct = 100.0
            eff_gpu_bw = vram_bw * (0.74 if not is_moe else 0.62)
            t_weights = active_gib / max(eff_gpu_bw, 20.0)
            t_kv = (kv_per_stream_gib * 0.55) / max(vram_bw * 0.65, 20.0) + attn_pen
            single_tps = (1.0 / max(t_weights + t_kv, 0.0008)) * spec["spec_mult"]

            prefill_tps = (gpu["tflops"] * gcnt * 11.6 * (1.0 if not is_moe else 1.45)) / max(active_gib / 15.0, 0.35)
            prefill_tps *= prefill_boost / (1.0 + 0.0018 * max(0, ctx_k - 16))

            kv_budget = vram_free_after_weights + usable_ram * 0.25
            max_conc = max(1, min(256, int(math.floor(kv_budget / kv_per_stream_gib))))
            loadable_ctx_k = min(spec["max_ctx_k"], max(4, int(kv_budget / max(kv_per_1k_gib, 0.005))))
            status = "ready"
            if spill_streams > 0 and req_conc > vram_conc_cap:
                tier_label = f"全显存 ({vram_conc_cap}路驻留·超并发KV溢出RAM)"
            else:
                tier_label = "全显存高速驻留"
            mode_label = "Cosmic 极速狂飙" if is_moe else ("vLLM 官方" if req_conc >= 4 else "普通模式")
        elif is_moe and (size_gib + min(kv_per_stream_gib, kv_total_pool_budget)) <= unified_pool and size_gib <= unified_pool:
            desired_kv_vram = kv_per_stream_gib * min(req_conc, 6)
            vram_kv_alloc = min(desired_kv_vram, max(0.8, usable_vram - 2.5) * 0.45)
            vram_for_experts = max(0.5, usable_vram - min(2.5, usable_vram * 0.16) - vram_kv_alloc)
            cov = min(1.0, vram_for_experts / max(size_gib, 1.0))
            hit = min(0.96, 0.06 + 0.88 * (cov ** 0.72))
            vram_hit_pct = round(hit * 100.0, 1)

            gpu_bytes = active_gib * hit
            miss_bytes = active_gib * (1.0 - hit)
            t_gpu = gpu_bytes / max(vram_bw * 0.52, 10.0)
            t_miss = miss_bytes / ram_eff
            t_pcie = (active_gib * 0.045 * (1.0 - hit) + 0.015) / pcie_eff
            kv_bw = (vram_bw * 0.35) if vram_kv_alloc >= kv_per_stream_gib else ram_eff
            t_kv = (kv_per_stream_gib * 0.35) / max(kv_bw, 6.0) + attn_pen * 1.15
            t_overhead = 0.0085
            raw_tps = 1.0 / max(t_gpu + t_miss + t_pcie + t_kv + t_overhead, 0.002)

            eff_spec = 1.0 + (spec["spec_mult"] - 1.0) * (0.20 + 0.72 * (hit ** 1.1))
            single_tps = raw_tps * eff_spec
            if edition == "linux" and params_b >= 500 and ram_int >= 256:
                single_tps *= 1.24
                mode_label = "压缩宇宙模式"
            else:
                mode_label = "Cosmic 超级压缩" if size_gib > usable_vram * 1.6 else "Cosmic 极速狂飙"

            prefill_tps = (gpu["tflops"] * gcnt * 7.6) * (0.38 + 0.62 * hit) * prefill_boost / (1.0 + 0.002 * max(0, ctx_k - 16))
            max_conc = max(1, min(64, int(math.floor(kv_total_pool_budget / kv_per_stream_gib))))
            loadable_ctx_k = min(spec["max_ctx_k"], max(4, int(kv_total_pool_budget / max(kv_per_1k_gib, 0.005))))
            status = "ready" if single_tps >= 12 else ("playable" if single_tps >= 4 else "slow")
            tier_label = f"显存+内存联合 ({vram_hit_pct:.0f}% 显存命中)"
        elif not is_moe and size_gib <= unified_pool and kv_total_pool_budget >= min(kv_per_stream_gib, 0.25):
            max_weight_vram = max(0.5, usable_vram - min(kv_per_stream_gib * 0.5, usable_vram * 0.35))
            gpu_frac = min(1.0, max_weight_vram / max(size_gib, 1.0)) if size_gib <= usable_vram else min(0.95, usable_vram / max(size_gib, 1.0))
            vram_hit_pct = round(gpu_frac * 100.0, 1)
            t_gpu = (active_gib * gpu_frac) / max(vram_bw * 0.72, 10.0)
            t_cpu = (active_gib * (1.0 - gpu_frac)) / ram_eff
            kv_bw = (vram_bw * 0.45) if (size_gib + kv_per_stream_gib * 0.5 <= usable_vram) else ram_eff
            t_kv = (kv_per_stream_gib * 0.45) / max(kv_bw, 6.0) + attn_pen * 1.25
            single_tps = 1.0 / max(t_gpu + t_cpu + t_kv, 0.002)
            prefill_tps = gpu["tflops"] * gcnt * (4.8 if size_gib <= usable_vram else 3.5 * gpu_frac) * prefill_boost / (1.0 + 0.0025 * max(0, ctx_k - 16))
            max_conc = max(1, min(32, int(math.floor(kv_total_pool_budget / kv_per_stream_gib))))
            loadable_ctx_k = min(spec["max_ctx_k"], max(2, int(kv_total_pool_budget / max(kv_per_1k_gib, 0.005))))
            status = "ready" if (size_gib <= usable_vram and single_tps >= 12) else ("playable" if single_tps >= 4 else "slow")
            if size_gib <= usable_vram:
                tier_label = "全权重显存 · 长文本KV溢出RAM"
            else:
                tier_label = f"稠密内存混跑 ({vram_hit_pct:.0f}% 显存)"
            mode_label = "普通模式"

        if status != "insufficient":
            eff_c = min(req_conc, max_conc)
            ram_bound = vram_hit_pct < 99.0 or (size_gib + kv_per_stream_gib * eff_c > usable_vram)
            step_eff = 0.36 if ram_bound else 0.72
            batch_efficiency = 1.0 + (eff_c - 1) * step_eff
            batch_gain = min(batch_efficiency, 1.0 + 16.0 * (1.0 - math.exp(-(eff_c - 1) / 14.0)))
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
        params_b = float(spec["params_b"])
        active_b = float(spec["active_b"])
        is_moe = bool(spec["is_moe"])
        size_gib = round(params_b * q_info["bytes_per_param"], 1)

        fits_storage = (ssd_int + hdd_int) >= size_gib * 1.05
        on_ssd = usable_ssd >= size_gib * 1.05
        load_bw = 3.2 if on_ssd else 0.16
        load_seconds = int(round(size_gib / load_bw))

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

        if cur["status"] in ("ready", "playable"):
            if params_b > max_deployable_b:
                max_deployable_b = params_b
            if cur["decode_tps"] > peak_tps:
                peak_tps = cur["decode_tps"]
            if cur["total_concurrent_tps"] > peak_total_tps:
                peak_total_tps = cur["total_concurrent_tps"]

        rows.append({
            "id": spec["id"],
            "name": spec["name"],
            "example": spec["example"],
            "repo_id": spec.get("repo_id", ""),
            "params_b": params_b,
            "active_b": active_b,
            "size_gib": size_gib,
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
            "storage_note": "NVMe 固态加载" if on_ssd else ("机械盘加载" if fits_storage else "硬盘空间不足"),
            "context_tiers": {
                "min": {"ctx_k": e_min["ctx_k"], "decode_tps": e_min["decode_tps"], "status": e_min["status"]},
                "mid": {"ctx_k": e_mid["ctx_k"], "decode_tps": e_mid["decode_tps"], "status": e_mid["status"]},
                "max": {"ctx_k": e_max["ctx_k"], "decode_tps": e_max["decode_tps"], "status": e_max["status"]},
            },
        })

    return {
        "inputs": {
            "gpu_model": gpu_model,
            "gpu_name": gpu["name"],
            "gpu_note": gpu.get("note", ""),
            "gpu_count": gcnt,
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
        },
        "summary": {
            "unified_pool_gib": round(unified_pool, 1),
            "max_deployable_b": max_deployable_b,
            "peak_tps": round(peak_tps, 1),
            "peak_total_tps": round(peak_total_tps, 1),
            "vram_bw_gbs": round(vram_bw, 0),
            "ram_bw_gbs": ram_bw,
            "ram_eff_gbs": ram_eff,
            "pcie_bw_gbs": pcie_bw,
            "unlock_effect_note": (
                "已激活 Tensor Core +38% Prefill 解封（影响「首字速度」列；单路生成仍受显存带宽决定）"
                if effective_unlock
                else (
                    "可点击开启以测试 Prefill +38% 首字加速（对单路出字带宽无改变）"
                    if gpu_supports_unlock
                    else "所选企业级 / 50 系显卡无需 GPU Unlock"
                )
            ),
        },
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
                    "note": v.get("note", ""),
                }
                for k, v in GPU_PROFILES.items()
            ],
            "quants": [{"id": k, "label": v["label"]} for k, v in QUANT_MULTIPLIERS.items()],
        },
    }
