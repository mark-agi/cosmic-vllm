<div align="center">

# Cosmic vLLM

**High-Speed Local, Cross-OS & Heterogeneous Multi-GPU AI Inference Runtime**  
**面向个人工作站、二手算力显卡与异构多卡的高速本地 AI 推理运行时**

[![Version](https://img.shields.io/badge/Linux-4.1.2-6366F1.svg)](https://github.com/mark-agi/cosmic-vllm)
[![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-06B6D4.svg)](#platform-support)
[![Benchmarks](https://img.shields.io/badge/5--GPU%20Benchmark-14.87x%20Decode%20%7C%20120.6x%20Prefill-8B5CF6.svg)](docs/BENCHMARK_REPORT_EN.md)
[![Tests](https://img.shields.io/badge/tests-281%20passing-10B981.svg)](#testing)

[**中文完整五卡实测报告 (Benchmark Report ZH)**](docs/BENCHMARK_REPORT_ZH.md) · [**Full 5-GPU Benchmark Report (EN)**](docs/BENCHMARK_REPORT_EN.md)

</div>

---

## Linux 4.1.2 · 本次验证范围

[Linux x86_64 downloads and SHA-256 files](https://github.com/mark-agi/cosmic-vllm/releases/tag/v4.1.2) · [其他平台下载](https://cosmicagi.cn/software#cosmic-vllm)

On the same Linux host with Qwen3.6-27B Q4_K_M, the 4.1.2 backend returned the following rates in two 160-token responses per configuration. Rates use total response time. Mixed cards add capacity and can increase latency.

| GPU configuration | 4.1.1 tokens/s | 4.1.2 tokens/s |
| --- | --- | --- |
| Tesla V100 PCIe 32 GB | 30.49 / 30.48 | 30.51 / 30.52 |
| Tesla V100 PCIe 32 GB + RTX 4070 12 GB, layer split | 28.26 / 28.28 | 28.29 / 28.24 |

本次主要修复启动参数、组件校验和设备选择。两轮数据没有显示明显提速。下文的 35B MoE、125B MoE 与其他显卡跑分来自早期特定环境，本轮未复现。比较时需匹配模型、量化、后端、显存、批次和计时口径。提示词处理速度不能作为逐字生成速度。

The following historical 35B and 125B results have not been independently reproduced for this release. Compare matching models, quantizations, backends and timing methods. Prompt processing and output generation measure different phases.

## Why Cosmic vLLM? / 为什么选择 Cosmic vLLM？

Mainstream local inference tools (`llama.cpp` / Ollama / LM Studio) collapse to single-digit tokens/sec once a model exceeds VRAM, while official `vLLM` refuses out-of-VRAM models, blocks legacy Volta (`sm_70`) GPUs like the **Tesla V100**, and cannot pair heterogeneous GPUs.

**Cosmic vLLM** unlocks flagship performance across consumer and enterprise GPUs — from **RTX 4090 48G** and **RTX 3080 20G** to **RTX 4070 12G** and **Tesla V100 16G (HBM2)** — with one unified OpenAI-compatible API, desktop studio UI, and calibrated hardware speed calculator:

- **RAM Extreme Compression（内存极限压缩）**：Run a **125B MoE (`61.9 GB = 3.1× VRAM`)** on a single **RTX 3080 20G** at **84.30 tok/s avg / 90.80 peak** (**`14.87×` decode** & **`120.6×` prefill** vs `llama.cpp`!) and **35B MoE** at **116.02 tok/s avg / 133.57 peak (`6.65×`)** while using **1.8 GB less VRAM**.
- **Long-Context Q4/Q8 KV Compression + MTP**：On **RTX 4090 48G**, save **4.9 GiB VRAM (-37.5%)** on `7B @ 128K`, and push `35B MoE @ 256K` to **212.81 tok/s (`+25.5%` faster)** while saving **2.0 GiB VRAM** (`216.1 tok/s` peak at 32K).
- **Tesla V100 16G (Volta `sm_70`) Full Acceleration on Both Linux & Windows**：
  - Revives modern `vLLM 0.31.0` on Linux V100 (`57.58 tok/s` where stock vLLM hard-refuses `sm_70 < 75`).
  - Native `sm_70` optimizations push V100 16G to **60.97 avg / 70.30 peak tok/s** on 35B MoE (`2.43×–2.81×` vs `llama.cpp`), beating both RTX 4070 12G and RTX 3080 20G in the same mode.
  - **Windows V100 Native Support (v4.0.1)**：Automatically detects Windows + `sm_70`, routes MoE/12B+ models to native CUDA 12 `sm_70` Super Compress Core, and configures `vLLM` with `float16` + `XFORMERS` without needing Linux `LD_PRELOAD` layers.
- **Heterogeneous Multi-GPU（跨代异构混搭）**：Pair **Tesla V100 16G (`sm_70`) + RTX 4070 12G (`sm_89`)** into **28 GB unified mixed VRAM** — turning single-card OOM on 27B Dense into **31.10 tok/s (32K Q4 KV)** and pushing 35B MoE to **105.80 tok/s & 4,092 tok/s prefill (`46.3×` vs single card)** where official `vLLM TP=2` refuses to run.
- **Linux GPU Unlock**：Built-in power/clock unlocking (`RTX 4070 12G` sustained `216W`).
- **v4.6 Silicon-Calibrated MoE-First Calculator (v4.1.1)**：Calibrated against all 5 physical GPU rigs (`38.5% -> 7.85%` MAPE across 21 core points), defaulting to sparse MoE models with accurate homogeneous multi-GPU & out-of-VRAM MoE hot-expert physics (e.g. single V100 16G 35B MoE `~61.5 tok/s`, Dual V100 32G 35B MoE `124.6 tok/s`, RTX 3080 20G 125B MoE `~90 tok/s`).
- **Geek Telemetry History Table & Live Logs Console (v4.1.1)**：Theme-native (light/dark adaptive, zero forced dark box) real-time monitoring workstation with mini inline SVG sparklines, rolling timestamped hardware history table, structured live engine & API gateway logs, active GPU process table with **One-Click Clear All VRAM** and **One-Click Uninstall Background Programs**, whole-machine model scan with restart persistence, independent NVIDIA Driver vs CUDA checks, and unified **Toolbox & AI Companion Library**.

---

## 5-GPU Real-Silicon Benchmark Highlights / 五卡真机实测核心数据

> Full tables, methodology, telemetry, and engineering breakdown: [**中文完整报告**](docs/BENCHMARK_REPORT_ZH.md) | [**Full English Report**](docs/BENCHMARK_REPORT_EN.md)

### Track 2: Oversized Models Beyond VRAM (RAM Extreme Compression)

![Oversized Models Beyond VRAM — RAM Extreme Compression](docs/charts/chart2_oversized_ram_compression.png)

| Hardware Config | Model (Size vs VRAM) | Official `vLLM` | `llama.cpp` / Ollama / LM Studio | **Cosmic vLLM Best Mode** | Speedup vs Mainstream |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **RTX 3080 20G** | **125B MoE** (`61.9G` · **3.1× VRAM**) | OOM | 5.67 tok/s (`15.7` prefill) | **84.30 avg / 90.80 peak** (`1,891` prefill) | **14.87× Decode · 120.6× Prefill** |
| **RTX 3080 20G** | **35B MoE** (`21.3G` · **1.1× VRAM**) | UNSUPPORTED | 17.45 tok/s (`180.9` prefill) | **116.02 avg / 133.57 peak** (`1,030` prefill) | **6.65× Decode · 5.69× Prefill · -1.8G VRAM** |
| **Tesla V100 16G** | **35B MoE** (`21.3G` · **1.3× VRAM**) | UNSUPPORTED | 25.04 tok/s (`87.6` prefill) | **60.97 avg / 70.30 peak** (`409` prefill) | **2.43× Avg · 2.81× Peak · 4.68× Prefill** |
| **RTX 4070 12G** | **35B MoE** (`21.3G` · **1.8× VRAM**) | OOM | 20.00 tok/s (`88.5` prefill) | **42.80 avg / 52.80 peak** (`414` prefill) | **2.14× Avg · 2.64× Peak · 4.67× Prefill** |
| **RTX 4070 12G** | **27B Dense** (`16.0G` · **1.3× VRAM**) | OOM | OOM | **2.30 tok/s** (`10.0 GiB` VRAM) | **Only engine with 0 OOM** |
| **Tesla V100 16G** | **27B Dense** (`16.0G` · **1.0× Cap**) | UNSUPPORTED | OOM Crash | **4.48 tok/s** (`13.2 GiB` VRAM) | **0 OOM (`1.95×` vs 4070)** |

### Track 1: Pure VRAM & Heterogeneous Mixed 28G (V100 16G + RTX 4070 12G)

![V100 16G + RTX 4070 12G Heterogeneous 28G Dual-GPU](docs/charts/chart3_v100_4070_heterogeneous_28g.png)

| Hardware Config | Workload | Mainstream Baseline | **Cosmic vLLM** | Advantage |
| :--- | :--- | :--- | :--- | :--- |
| **RTX 4090 48G** | 7B @ **128K** Pure VRAM | `llama.cpp` FP16 KV: `146.9 tok/s`, `13.0 GiB` | **Cosmic Super Compress (Q4 KV)**: `144.9 tok/s`, **`8.1 GiB`** | **Saves 4.9 GiB VRAM (-37.5%)** |
| **RTX 4090 48G** | 35B MoE @ **256K** Pure VRAM | `llama.cpp` FP16 KV: `169.6 tok/s`, `18.2 GiB` | **Cosmic Super Compress + MTP**: **`212.8 tok/s`**, **`16.2 GiB`** | **+25.5% Faster & -2.0 GiB VRAM** |
| **Tesla V100 16G** | 7B AWQ Official vLLM | Stock `vLLM 0.31.0`: **Hard Crash (`sm_70 < 75`)** | **Cosmic Volta Compatibility Layer**: **`57.58 avg / 60.23 peak`** | **Revives modern vLLM on V100** |
| **V100+4070 28G** | 27B Dense Pure Mixed VRAM | Stock `vLLM TP=2`: **UNSUPPORTED** (Single cards: **OOM**) | **Cosmic Mixed Split (32K Q4 KV)**: **`31.10 tok/s`** | **13.5× vs single 4070 · 6.9× vs single V100** |
| **V100+4070 28G** | 35B MoE Pure Mixed VRAM | Stock `vLLM TP=2`: **UNSUPPORTED** | **Cosmic Mixed Auto-Split**: **`105.80 tok/s` (`4,092` prefill)** | **46.3× Prefill vs single-card offload** |

### v4.5 Silicon-Calibrated Speed Calculator (`7.85%` MAPE)

![Cosmic vLLM v4.5 Calibrated Calculator Accuracy](docs/charts/chart5_calculator_v45_calibration.png)

---

## 3 Core Modes + 2 Official Engines + Unified Toolbox / 三大核心模式 + 两大官方推理引擎 + 工具箱

| Mode / 模式 | Category / 定位 | Best For / 适用场景 | Key Capabilities |
| :--- | :--- | :--- | :--- |
| **超极速模式 (Ultra Turbo)** | 核心模式 1 | Pure VRAM flagship speed on single/multi-GPU or Apple Silicon | Maximum HBM/GDDR bandwidth saturation, MTP speculative decoding, smart Volta `sm_70` CUDA routing |
| **适中模式 (Balanced Compress)** | 核心模式 2 | Daily sweet spot — fast decode + long context (`32K–256K`) | Q4/Q8 KV cache compression + RAM Extreme Compression + anti-OOM hybrid splitting |
| **超级压缩模式 (Super Compress)** | 核心模式 3 | Oversized 100B–671B+ models exceeding VRAM | Extreme VRAM + multi-channel RAM/SSD streaming & multi-NUMA scheduling |
| **llama.cpp 官方推理** | 官方原生引擎 1 | Open-source native GGUF baseline | Standard upstream `llama-server` with explicit GPU checkboxes & heterogeneous `--tensor-split` |
| **vLLM 官方推理** | 官方原生引擎 2 | High-concurrency multi-user API serving | Continuous batching + Tensor Parallelism + Volta `sm_70` (`float16`/`XFORMERS`) compatibility |

> **Unified Toolbox（工具箱）**：All hardware plugins (`GPU Unlock`, `V100 专属优化`, `单卡极限工具`), independent `NVIDIA 驱动` / `CUDA Toolkit` installers, `多模态视频/图像引擎` (CUDA PyTorch + V100 FP16 guard), `模型微调`, and `一键安装常用软件库` (`Cosmic Bots`, `CC Switch`, `ChatGPT / Codex CLI`, `ToDesk`, `Tailscale`) are cleanly organized outside the inference selector.

---

## Platform Support

- **Windows** (`x64`, NVIDIA CUDA 12 / Volta `sm_70` through Ada/Blackwell, native Electron Desktop Studio + UTF-8 hardened runtime)
- **Linux** (`x64`, Ubuntu/Debian, NVIDIA CUDA 12/13, one-click `scripts/cosmicvllm-linux-gpu-unlock.sh`, Volta Compatibility Layer, heterogeneous multi-GPU, systemd service)
- **macOS** (`Apple Silicon`, unified memory optimized **Cosmic Apple Optimal** engine + native LoRA fine-tuning studio)

---

## Quick Start / 快速开始

### 1. Run the Local API Gateway (`http://127.0.0.1:1234`)

```bash
# Using uv (recommended)
uv run --with fastapi --with uvicorn --with pydantic --with httpx \
  python -m cosmicvllm serve --host 127.0.0.1 --port 1234
```

OpenAI-compatible endpoints are exposed immediately at `http://127.0.0.1:1234/v1/chat/completions` alongside the built-in v4.5 hardware speed calculator (`/api/calculator/estimate`).

### 2. Run the Desktop App (Electron + React)

```bash
cd desktop
npm install
npm run dev
```

### 3. Linux GPU Unlock (Optional, NVIDIA Linux)

```bash
sudo bash scripts/cosmicvllm-linux-gpu-unlock.sh
```

---

## Testing

```bash
uv run --with pytest --with fastapi --with httpx --with uvicorn --with pydantic \
  python -m pytest -q tests/
```

All **257 tests** cover engine routing, Linux/Windows Volta (`sm_70`) optimizations, UTF-8 spawn safety, heterogeneous multi-GPU splitting, v4.5 physics calculator calibration, hotplug recovery, and gateway security.

---

## Documentation

- [中文五卡真机完整测试报告 (`docs/BENCHMARK_REPORT_ZH.md`)](docs/BENCHMARK_REPORT_ZH.md)
- [Full 5-GPU Real-Silicon Benchmark Report (`docs/BENCHMARK_REPORT_EN.md`)](docs/BENCHMARK_REPORT_EN.md)
- [Benchmark Charts (`docs/charts/`)](docs/charts/)
