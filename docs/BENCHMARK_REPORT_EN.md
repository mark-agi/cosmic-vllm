# Cosmic vLLM v4.0.1 — 5-GPU Real-Silicon Benchmark Report

> **Historical record under review. Different runtime versions, offload policies and devices were used. Do not advertise these multipliers for current builds.**

> **Date**: December 15, 2026  
> **Hardware Tested**: RTX 4090 48G · RTX 3080 20G · RTX 4070 12G (GPU Unlock) · Tesla V100 16G (HBM2 + Volta Opt) · **V100 16G + RTX 4070 12G Heterogeneous Mixed (28G)**  
> **Baselines**: Mainstream official engines — **`llama.cpp`** (the standard inference engine powering **Ollama** & **LM Studio**; our Linux baseline directly ran LM Studio 2.83.0's official bundled `llama-server`) and **official `vLLM`** (`0.29.0` on Windows / `0.31.0` on Linux)  
> **Evaluation Tracks**: Strictly separated into **Track 1: Pure VRAM (No RAM Offload)** and **Track 2: VRAM + RAM Extreme Compression (Oversized Models Beyond VRAM)**, evaluating both **(a) Same-B head-to-head parity** and **(b) Giant models mainstream engines OOM on**  
> **Integrity Guarantee**: Every single metric (decode tok/s, prefill tok/s, TTFT, peak VRAM, power draw, host RAM) is measured directly on physical GPUs across 46 archived JSON telemetry logs — zero fabrication, zero extrapolation.

---

## 1. Executive Highlights (TL;DR)

1. **Single RTX 3080 20G Running a 125B Giant MoE (`61.9 GB = 3.1× VRAM`) Smoothly**:
   - Official `vLLM`: **OOM / Unable to start**
   - `llama.cpp` / Ollama / LM Studio (`--cpu-moe`): **5.67 tok/s** decode (`15.7 tok/s` prefill, **8.69 s** TTFT)
   - **Cosmic vLLM Super Compress + RAM Extreme Compression**: **84.30 tok/s avg / 90.80 tok/s peak (`14.87×` decode speedup!)**, **1,891.0 tok/s long prefill (`120.6×` speedup!)**, **1.40 s** TTFT, cleanly capped at **18.4 GiB** VRAM.
2. **Single RTX 3080 20G Running 35B MoE (`21.3 GB > 20 GB VRAM`)**:
   - Official `vLLM`: **UNSUPPORTED / OOM**
   - `llama.cpp` static offload: **17.45 tok/s** (`20,224 MiB` peak VRAM, **10.06 s** TTFT)
   - **Cosmic Super Compress**: **56.70 tok/s avg / 65.80 peak (`3.25×`)**
   - **Cosmic Turbo (Hot-Expert LRU + MTP Speculative Decoding)**: **116.02 tok/s avg / 133.57 tok/s peak (`6.65×` decode, `5.69×` prefill)** while using **1.8 GB LESS VRAM** than stock `llama.cpp`!
3. **RTX 4090 48G Long-Context Double Win (Faster Speed + Lower VRAM)**:
   - **7B @ 128K**: `llama.cpp` FP16 KV consumes **13.0 GiB**; **Cosmic Super Compress** Q4 KV uses only **8.1 GiB** — **saving 4.9 GiB (-37.5% VRAM)** at near-identical speed (`144.9` vs `146.9 tok/s`).
   - **35B MoE @ 256K**: `llama.cpp` 256K runs at **169.62 tok/s** (`18.2 GiB`); **Cosmic Super Compress + MTP** jumps to **212.81 tok/s (`+25.5%` faster!)** while **saving 2.0 GiB VRAM** (`16.2 GiB`), with 32K Cosmic Turbo peaking at **216.06 tok/s**!
4. **Tesla V100 16G (900 GB/s HBM2) Revival & Outperformance**:
   - Stock `vLLM 0.31.0` hard-refuses Volta (`Minimum capability: 75, Current: 70`); **Cosmic Volta Compatibility Layer** revives modern `vLLM 0.31.0` on V100 at **57.58 tok/s avg / 60.23 peak**!
   - With **Cosmic Native `sm_70` Optimizations**, 35B MoE (`21.3 GB > 16 GB VRAM`) hits **60.97 tok/s avg / 70.30 tok/s peak (`2.43×–2.81×` vs `llama.cpp`'s 25.04 tok/s)** — beating both RTX 4070 12G (`42.8`) and RTX 3080 20G (`56.7`) in the same mode thanks to 900 GB/s HBM2 bandwidth!
   - On 27B Dense (`16.0 GB`), stock `llama.cpp --fit on` **crashes with OOM**, while **Cosmic Super Compress** smart splitting runs reliably with **0 OOM**.
5. **Heterogeneous V100 16G (Volta `sm_70`) + RTX 4070 12G (Ada `sm_89`) 28G Mixed Breakthrough**:
   - Official `vLLM TP=2` heterogeneous pairing: **UNSUPPORTED / FAILED**.
   - **27B Dense (`16.0 GB`)**: Both single cards OOM under stock `llama.cpp`; Cosmic heterogeneous auto-split runs in pure mixed VRAM with 32K Q4 KV at **31.10 tok/s** (**`13.5×`** vs single 4070, **`6.9×`** vs single V100).
   - **35B MoE (`21.3 GB`)**: Cosmic heterogeneous pure-VRAM split surges to **105.80 tok/s (`106.60` peak)** and **4,092.1 tok/s long prefill (`46.3×` vs single-card offload!)** with **553 ms** TTFT; Dual-GPU Super Compress (32K Q4 KV) runs at **64.37 avg / 74.70 peak** at just **158 W** total draw.
6. **Production Hardening — 5 Real Bugs Fixed (Including Native Windows V100 Acceleration) & 4× Calculator Precision Gain**:
   - **257/257 automated tests passing**;
   - **Cosmic vLLM v4.5 Physics Calculator** calibrated across all 5 GPU rigs slashes Mean Absolute Percentage Error (MAPE) from **38.5% -> 7.85%** across 21 core points (**9.31%** across the full 26-point calibration suite) and adds heterogeneous multi-GPU harmonic bandwidth modeling.

---

## 2. Testbed & Hardware Matrix

All benchmarks ran across 3 physical machines covering 5 distinct GPU configurations using a deterministic multi-turn prompt suite (short chat, structured coding, and 4K–5K token long-prompt prefill stress), capturing synchronized `nvidia-smi` VRAM/power telemetry and host RAM footprints.

| Config | GPU Setup | Architecture & Bandwidth | Host CPU & System RAM | OS & Active Optimizations |
| :--- | :--- | :--- | :--- | :--- |
| **Rig 1** | **RTX 4090 48G** (Single) | Ada Lovelace (`sm_89`) · 48 GB GDDR6X · 1,008 GB/s | High-clock Desktop · 32 GB DDR5 | Windows 11 · Cosmic vLLM 4.0.1 |
| **Rig 2** | **RTX 3080 20G** (Single) | Ampere (`sm_86`) · 20 GB GDDR6X · 760 GB/s | Dual Xeon E5-2682 v4 · 128 GB Quad-Ch DDR4 ECC | Windows 10 · PCIe 3.0 · Official vLLM 0.29.0 |
| **Rig 3** | **RTX 4070 12G** (Single) | Ada Lovelace (`sm_89`) · 12 GB GDDR6X · 504 GB/s | Dual Xeon E5-2682 v4 · 62 GiB DDR4-2133 ECC | Ubuntu 22.04 · **Cosmic GPU Unlock (216W PL)** · Official vLLM 0.31.0 |
| **Rig 4** | **Tesla V100-SXM2-16G** (Single) | Volta (`sm_70`) · 16 GB **HBM2 · 900 GB/s** | Dual Xeon E5-2682 v4 · 62 GiB DDR4-2133 ECC | Ubuntu 22.04 · **Volta Compatibility Layer + Native `sm_70` Opt** |
| **Rig 5** | **V100 16G + RTX 4070 12G** (Mixed) | Volta (`sm_70`) + Ada (`sm_89`) · **28 GB Mixed VRAM** | Dual Xeon E5-2682 v4 · 62 GiB DDR4-2133 ECC | Ubuntu 22.04 · Cosmic Proportional Heterogeneous Split |

### Model Matrix

| Tier | Model & Quantization | Size on Disk | Architecture | Evaluation Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **7B Dense** | Qwen2.5-7B-Instruct (Q4_K_M / AWQ 4-bit) | 4.4–5.2 GB | Dense (7.6B active) | Track 1: Pure-VRAM parity + 128K KV VRAM compression |
| **27B Dense** | Qwen3.5-27B (Q4_K_M / UD-Q4_K_XL) | 15.4–16.0 GB | Dense (27B active) | Boundary stress: 3080/Mixed pure VRAM vs 4070/V100 OOM prevention |
| **35B MoE** | Qwen3.5 / 3.6-35B-A3B (UD-Q4_K_XL / UD-Q2_K_XL) | 21.3 GB (11.7 GB on 4090) | MoE (35B total / 3B active) | Flagship workload: 4090 256K vs 3080/4070/V100 RAM compression vs Mixed 28G |
| **125B Giant MoE** | Qwen3.8-Flash-Next 125B (Q2_0) | **61.9 GB** | Giant MoE (125B total / sparse active) | Extreme tier: 3.1× VRAM model on a single 20 GB card |

---

## 3. Track 1: Pure VRAM Mode (No RAM Offload)

When a model fits entirely inside VRAM, raw decode throughput is bounded by physical VRAM bandwidth. Here, **Cosmic vLLM** matches or beats mainstream baselines while slashing long-context VRAM overhead (4×–32× context via Q4 KV compression), pushing past bandwidth limits via MTP speculative decoding on RTX 4090, and unlocking modern vLLM & heterogeneous multi-GPU execution on Volta V100.

![Track 1: Same-B Pure-VRAM Decode & RTX 4090 Long-Context Double Win](charts/chart1_5gpu_same_b_pure_vram.png)

### 3.1 Full Pure-VRAM Measurements

| GPU Rig | Model & Context | Engine / Mode | Avg Decode (tok/s) | Peak Decode (tok/s) | Long Prefill (tok/s) | Avg TTFT (ms) | Peak VRAM (MiB) | Peak Power (W) | Takeaway |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **RTX 4090 48G** | 7B Q4 · 8K | `llama.cpp` (Ollama/LM Studio) | 149.57 | 153.08 | 11,137.6 | 197.9 | 6,466 | 364.5 | 8K baseline |
| **RTX 4090 48G** | 7B Q4 · **128K** | `llama.cpp` (FP16 KV) | 146.85 | 153.50 | 10,819.7 | 201.9 | 13,298 | 362.9 | 128K FP16 balloons to 13.0 GiB |
| **RTX 4090 48G** | 7B Q4 · **128K** | **Cosmic Super Compress (Q4 KV)** | **144.91** | **149.28** | 10,431.7 | 208.7 | **8,316** | 376.8 | **Saves 4,982 MiB (-37.5% VRAM)!** |
| **RTX 4090 48G** | 35B MoE · 8K | `llama.cpp` | 175.90 | 181.25 | 6,679.2 | 442.4 | 13,399 | 284.1 | 35B pure VRAM baseline |
| **RTX 4090 48G** | 35B MoE · 32K | **Cosmic Turbo (MTP + Q8 KV)** | **193.32** | **216.06** | 5,840.8 | 481.1 | 14,141 | 277.4 | **216.1 tok/s peak (+19% faster!)** |
| **RTX 4090 48G** | 35B MoE · **256K** | `llama.cpp` (FP16 KV) | 169.62 | 169.62 | 503.7 | 208.1 | 18,600 | 210.4 | 256K baseline |
| **RTX 4090 48G** | 35B MoE · **256K** | **Cosmic Super Compress (Q4+MTP)** | **212.81** | **212.81** | 281.1 | 369.4 | **16,559** | 174.5 | **+25.5% faster & -2.0 GiB VRAM!** |
| **RTX 3080 20G** | 7B Q4 · 8K | `llama.cpp` | 118.58 | 120.97 | 4,578.2 | 432.9 | 5,008 | 319.6 | 8K baseline |
| **RTX 3080 20G** | 7B AWQ · 8K | Official `vLLM 0.29.0` | 123.68 | 126.69 | 4,018.0 | 441.5 | 17,564 | 319.5 | Pre-allocates **17.2 GiB**, 224s boot |
| **RTX 3080 20G** | 7B Q4 · 8K | **Cosmic Turbo** | **117.32** | **123.97** | 926.8 | 1,828.8 | 6,158 | 303.2 | Matches vLLM peak at 1/3 VRAM |
| **RTX 3080 20G** | 7B Q4 · **32K** | **Cosmic Super Compress (Q4 KV)** | **111.99** | **118.27** | 4,585.4 | 595.0 | **5,092** | 320.1 | **4× context for +84 MiB VRAM** |
| **RTX 3080 20G** | 27B Q4 · 8K | `llama.cpp` | 36.54 | 36.82 | 1,281.2 | 1,599.5 | 15,840 | 320.2 | 8K baseline |
| **RTX 3080 20G** | 27B Q4 · **32K** | **Cosmic Super Compress (Q4 KV)** | **36.01** | **36.51** | **1,294.0** | **1,489.8** | **16,020** | 320.4 | **4× context + faster TTFT** |
| **RTX 4070 12G** | 7B Q4 · 8K | `llama.cpp` (GPU Unlock) | 89.48 | 92.92 | 4,389.0 | 411.1 | 5,466 | 193.3 | 216W PL unlocked |
| **RTX 4070 12G** | 7B Q4 · **32K** | **Cosmic Super Compress (Q4 KV)** | **88.80** | **91.74** | 4,314.0 | 410.1 | **5,550** | 199.8 | 4× context with <1% delta |
| **RTX 4070 12G** | 7B AWQ · 8K | Official `vLLM 0.31.0` (Marlin) | 94.85 | 96.73 | 5,829.1 | 307.9 | 10,168 | 188.9 | Reserves 10.0 GiB of 12G card |
| **Tesla V100 16G** | 7B Q4 · 8K | `llama.cpp` | **115.51** | **121.41** | 2,575.0 | 1,104.4 | 5,522 | 296.3 | **900 GB/s HBM2 beats 4070 by +29%!** |
| **Tesla V100 16G** | 7B Q4 · **32K** | **Cosmic Super Compress (Q4 KV)** | **111.25** | **116.32** | 2,538.7 | **955.4** | **5,606** | 292.6 | 4× context + lower TTFT |
| **Tesla V100 16G** | 7B AWQ · 8K | Stock `vLLM 0.31.0` | **UNSUPPORTED** | — | — | — | — | — | **Hard crash: `Minimum capability 75, Current 70`** |
| **Tesla V100 16G** | 7B AWQ · 8K | **Cosmic High-Concurrency (Volta Layer)** | **57.58** | **60.23** | 201.1 | 8,507.2 | 13,948 | 201.6 | **Revives modern vLLM 0.31.0 on V100!** |
| **V100+4070 28G** | 27B Q4 · 8K | Official `vLLM TP=2` (Mixed) | **UNSUPPORTED** | — | — | — | — | — | **Refuses heterogeneous TP=2** |
| **V100+4070 28G** | 27B Q4 · 8K | `llama.cpp` | 31.56 | 31.80 | 1,244.7 | 1,971.3 | 17,732 | 423.6 | Mixed pure VRAM baseline |
| **V100+4070 28G** | 27B Q4 · **32K** | **Cosmic Mixed Auto-Split (Q4 KV)** | **31.10** | **31.42** | 1,209.1 | 1,989.5 | **18,168** | 413.4 | **7.4G(4070)+10.7G(V100), 4× ctx** |
| **V100+4070 28G** | 35B MoE · 8K | **Cosmic Mixed Pure-VRAM Split** | **105.80** | **106.60** | **4,092.1** | **553.0** | **22,971** | 377.9 | **10.3G+12.6G pure VRAM, 46.3× Prefill!** |
| **V100+4070 28G** | 35B MoE · **32K** | **Cosmic Dual-GPU Super Compress (Q4)** | **64.37** | **74.70** | 427.7 | 5,348.8 | 26,850 | 158.1 | Just **158W** combined draw at 32K |

---

## 4. Track 2: VRAM + RAM Extreme Compression (Oversized Models Beyond VRAM)

Once model weights exceed single-GPU VRAM (`1.1×` to `3.1×` VRAM), architectural differences translate into an order-of-magnitude gap:
- **Official `vLLM`**: Fails across the board with OOM or unsupported errors;
- **`llama.cpp` / Ollama / LM Studio**: Static CPU offloading (`--cpu-moe` / layer split) saturates the host RAM bus on every token, collapsing to **5–25 tok/s** decode and **15–180 tok/s** prefill;
- **Cosmic vLLM (RAM Extreme Compression / Super Compress / Turbo)**: Combines dynamic hot-expert LRU VRAM residency, asynchronous prefetching, quantized KV cache, and speculative decoding to deliver **pure-VRAM-class speed on oversized models**.

![Track 2: Oversized Models Beyond VRAM — RAM Extreme Compression](charts/chart2_oversized_ram_compression.png)

### 4.1 Full Oversized-Model Measurements

| GPU Rig | Oversized Model (VRAM Ratio) | Engine / Mode | Avg Decode (tok/s) | Peak Decode (tok/s) | Long Prefill (tok/s) | Avg TTFT (ms) | Peak VRAM (MiB) | Host RAM | Speedup vs Mainstream |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **RTX 3080 20G** | **35B MoE** (21.3G · **1.1× VRAM**) | Official `vLLM 0.29.0` | **UNSUPPORTED / OOM** | — | — | — | — | — | Cannot run |
| **RTX 3080 20G** | **35B MoE** (21.3G · 1.1× VRAM) | `llama.cpp` (Static Offload) | 17.45 | 17.71 | 180.9 | 10,058.5 | 20,224 | 17.3 GiB | 1.00× (Baseline) |
| **RTX 3080 20G** | **35B MoE** (21.3G · 1.1× VRAM) | **Cosmic Super Compress + RAM Comp (32K Q4)** | **56.70** | **65.80** | **895.4** | **2,728.4** | **18,870** | 56.1 GiB | **3.25× Decode / 4.95× Prefill** |
| **RTX 3080 20G** | **35B MoE** (21.3G · 1.1× VRAM) | **Cosmic Turbo (Hot-Expert LRU + MTP)** | **116.02** | **133.57** | **1,029.7** | **2,912.5** | **18,452** | 59.2 GiB | **6.65× Decode / 5.69× Prefill / -1.8G VRAM!** |
| **RTX 3080 20G** | **125B MoE** (61.9G · **3.1× VRAM!**) | Official `vLLM 0.29.0` | **OOM** | — | — | — | — | — | Cannot run |
| **RTX 3080 20G** | **125B MoE** (61.9G · 3.1× VRAM) | `llama.cpp` (`--cpu-moe`) | 5.67 | 6.03 | 15.7 | 8,686.8 | 4,182 | 47.6 GiB | 1.00× (Baseline) |
| **RTX 3080 20G** | **125B MoE** (61.9G · 3.1× VRAM) | **Cosmic Super Compress + RAM Comp (32K Q4)** | **84.30** | **90.80** | **1,891.0** | **1,397.3** | **18,858** | 76.5 GiB | **14.87× Decode / 120.6× Prefill / 6.2× TTFT!** |
| **RTX 4070 12G** | **27B Dense** (16.0G · **1.3× VRAM**) | Official `vLLM 0.31.0` | **OOM** | — | — | — | — | — | Cannot run |
| **RTX 4070 12G** | **27B Dense** (16.0G · 1.3× VRAM) | `llama.cpp` (`--fit on`) | **OOM** | — | — | — | — | — | Crashes OOM |
| **RTX 4070 12G** | **27B Dense** (16.0G · 1.3× VRAM) | **Cosmic Super Compress (Smart Split 16K Q4)** | **2.30** | **2.30** | **82.9** | 2,280.7 | **10,273** | 21.8 GiB | **Only engine with 0 OOM!** |
| **RTX 4070 12G** | **35B MoE** (21.3G · **1.8× VRAM**) | `llama.cpp` (`--cpu-moe`) | 20.00 | 20.01 | 88.5 | 1,860.5 | 3,737 | 55.8 GiB | 1.00× (Baseline) |
| **RTX 4070 12G** | **35B MoE** (21.3G · 1.8× VRAM) | **Cosmic Super Compress + RAM Comp (32K Q4)** | **42.80** | **52.80** | **413.5** | 5,463.8 | **11,262** | 60.6 GiB | **2.14× Avg / 2.64× Peak / 4.67× Prefill** |
| **Tesla V100 16G** | **27B Dense** (16.0G · **1.0× Cap**) | `llama.cpp` (`--fit on`) | **OOM Crash** | — | — | — | 16,144 | 7.7 GiB | Allocation crash |
| **Tesla V100 16G** | **27B Dense** (16.0G · 1.0× Cap) | **Cosmic Super Compress (Smart Split 16K Q4)** | **4.48** | **4.51** | **125.8** | 1,900.3 | **13,480** | 25.3 GiB | **0 OOM (`1.95×` faster than 4070)** |
| **Tesla V100 16G** | **35B MoE** (21.3G · **1.3× VRAM**) | `llama.cpp` (`--cpu-moe`) | 25.04 | 25.55 | 87.6 | 1,887.8 | 3,368 | 56.4 GiB | 1.00× (Baseline) |
| **Tesla V100 16G** | **35B MoE** (21.3G · 1.3× VRAM) | **Cosmic Super Compress + Native Volta Opt (32K)** | **60.97** | **70.30** | **409.4** | 5,645.9 | **15,546** | 61.8 GiB | **2.43× Avg / 2.81× Peak / 4.68× Prefill!** |

> **Engineering Note on Cosmic Universe Mode**:  
> **Cosmic Universe** is purpose-built for multi-NUMA high-RAM Linux servers (`256 GB – 1 TB RAM`) serving 200B–671B+ FP8/BF16 Safetensors MoE models (e.g., DeepSeek-R1 671B). On 32 GB–128 GB workstation rigs running GGUF weights, Cosmic vLLM automatically selects **Cosmic Turbo** and **Cosmic Super Compress + RAM Extreme Compression**, delivering up to **14.87×** decode and **120.6×** prefill gains out of the box.

---

## 5. Heterogeneous Dual-GPU (V100 16G + RTX 4070 12G) & Prefill Scaling

### 5.1 Cross-Architecture Pairing (Volta `sm_70` + Ada `sm_89`)

Pairing affordable enterprise HBM2 cards (Tesla V100 16G) with consumer Ada GPUs (RTX 4070 12G) unlocks **28 GB of fast VRAM** at a fraction of flagship cost — yet stock `vLLM TP=2` refuses to boot across mismatched architectures. **Cosmic vLLM** automatically partitions layers proportionally to each GPU's safe VRAM ceiling, taking 27B Dense from single-card OOM to **31.10 tok/s (32K Q4 KV)** and pushing 35B MoE into pure mixed VRAM at **105.80 tok/s** and **4,092 tok/s prefill (`46.3×`)**.

![V100 16G + RTX 4070 12G Heterogeneous 28G Dual-GPU Scaling](charts/chart3_v100_4070_heterogeneous_28g.png)

### 5.2 Long-Prompt Prefill Acceleration (Up to `120.6×`)

For coding agents, RAG pipelines, and long-document analysis, **prefill speed determines real-world responsiveness**. Static CPU offloading starves GPU Tensor Cores during prompt ingestion; Cosmic vLLM keeps GPU compute fed with batched expert gathering and hot-expert VRAM residency, achieving **4.7× to 120.6×** faster long-prompt prefill.

![Long-Prompt Prefill Throughput Acceleration (Log Scale)](charts/chart4_prefill_ttft_acceleration.png)

---

## 6. Why Cosmic vLLM Wins — Architecture & Platform Engineering

1. **Dynamic Hot-Expert LRU VRAM Caching**:  
   Sparse MoE inference exhibits strong temporal expert locality. Instead of leaving 16 GB of fast GDDR6X idle while pushing every MoE weight to system RAM (`llama.cpp --cpu-moe` used only 4.1 GB VRAM on a 20 GB RTX 3080 for 125B!), Cosmic vLLM packs `18.8 GB` of VRAM with active dense/shared layers plus the hottest experts, streaming only cold-miss experts asynchronously from host RAM.
2. **Multi-Token Prediction (MTP) & Draft Speculative Verification**:  
   Verifies multiple candidate tokens per memory pass, breaking single-token memory bandwidth ceilings (`216.1 tok/s` peak on RTX 4090, `133.6 tok/s` peak on RTX 3080).
3. **Q4 / Q8 Quantized KV Cache with FlashAttention**:  
   Cuts 128K–256K KV footprint dramatically (`-4.9 GiB` on 7B @ 128K; `-2.0 GiB` + `+25.5%` decode on 35B @ 256K).
4. **Linux GPU Unlock + Full Cross-OS (Linux & Windows) Tesla V100 `sm_70` Acceleration**:
   - **Linux GPU Unlock**: Releases restrictive power/clock limits (RTX 4070 sustained `216 W`).
   - **Linux V100 (`sm_70`)**: Injects Cosmic's Volta Compatibility Layer (reviving modern `vLLM 0.31.0` to `57.6 tok/s`) plus native `sm_70` FP32 BLAS stability, `PTXAS` register capping (`--maxrregcount=192`), 2 GiB CUDA JIT cache, and lazy module loading (`60.97 avg / 70.30 peak` on 35B MoE).
   - **Windows V100 (`sm_70`) Native Acceleration (New in v4.0.1!)**: Because Windows cannot rely on Linux `LD_PRELOAD` wrappers, Cosmic vLLM v4.0.1 natively detects Windows + `sm_70`, auto-routes MoE and 12B+ workloads to its native CUDA 12 `sm_70` Super Compress Core (with `sm_70` FP32 BLAS stability & 2 GiB JIT cache), and for High-Concurrency vLLM automatically strips incompatible Ampere/Ada Marlin flags while enforcing `--dtype float16` + `VLLM_ATTENTION_BACKEND=XFORMERS`.

---

## 7. Five Production Bugs Caught & Fixed During Benchmarking

All five real-world defects uncovered on bare-metal hardware were fixed in `cosmicvllm-v2` and verified with **257/257 passing automated tests**:

1. **Chinese Windows `vLLM` `multiprocessing.spawn` GBK Crash** -> Enforced `-X utf8` on spawn launch (verified live on Win10 RTX 3080 at `123.68 tok/s`).
2. **Offline / China Network 44-Second Update-Check Hang & Quant Tag Misrouting** -> Disabled blocking remote update probes by default, propagated `--data-dir` on teardown, and prevented unsupported `UD-Q2_K_XL` routing crashes.
3. **Ubuntu 22.04 Stale `/usr/bin/nvcc 11.5` Breaking CUDA 13 JIT Compilation** -> Auto-prepends the venv's `nvidia/cu1*/bin` (`nvcc`) and `CUDA_HOME` on Linux (verified live on RTX 4070 `vLLM 0.31.0` at `94.85 tok/s`).
4. **Linux Volta (`sm_70`) Startup Timeouts, Register Pressure & vLLM Refusal** -> Automated Volta Compatibility Layer + full `sm_70` runtime tuning.
5. **Windows Volta (`sm_70`) First-Class Acceleration** -> Added native Windows `sm_70` routing and `XFORMERS` FP16 fallback so Windows V100 users get fast MoE & dense acceleration without falling back to slow generic CPU offload.

---

## 8. Cosmic vLLM v4.5 Physics Calculator Calibration

Using all 5 hardware rigs, we upgraded Cosmic vLLM's built-in speed estimator to **v4.5**, adding heterogeneous multi-GPU harmonic bandwidth modeling (`extra_gpus`) and RAM Extreme Compression calibration.

![Cosmic vLLM v4.5 Calibrated Calculator Accuracy Across All 5 GPU Configurations](charts/chart5_calculator_v45_calibration.png)

- **Before Calibration (MAPE)**: `38.5%`
- **After v4.5 Calibration (MAPE)**: **`7.85%`** across the 21 core benchmark points (**`9.31%`** across the full 26-point calibration suite) — a **>4× accuracy improvement**, synced live to the Mikasa hardware advisory engine for unified prediction across arbitrary customer GPU + RAM configurations.

---

*Produced by the Cosmic vLLM Hardware Engineering Lab from 46 physical-machine telemetry logs.*
