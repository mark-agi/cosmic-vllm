<div align="center">

# Cosmic Factory · 奇点工厂

Formerly Cosmic vLLM. 原有数据目录、模型文件、API 和升级标识继续沿用。

**High-Speed Local, Cross-OS & Heterogeneous Multi-GPU AI Inference Runtime**  
**面向个人工作站、二手算力显卡与异构多卡的高速本地 AI 推理运行时**

[![Version](https://img.shields.io/badge/Linux-4.1.3-6366F1.svg)](https://github.com/mark-agi/cosmic-vllm)
[![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-06B6D4.svg)](#platform-support)

[**工作站实测 · Workstation measurements**](docs/workstation-measurements.md) · [**历史测试记录（待复核）**](docs/BENCHMARK_REPORT_ZH.md) · [**Archived measurements (under review)**](docs/BENCHMARK_REPORT_EN.md)

</div>

---

## Linux 4.1.3 · 奇点工厂

[Linux x86_64 downloads and SHA-256 files](https://github.com/mark-agi/cosmic-vllm/releases/tag/v4.1.3) · [其他平台下载](https://cosmicagi.cn/software#cosmic-vllm)

本版提供加载剩余时间、运行核心识别、已就绪模型的长短任务分流和混合显卡算力估算。Windows 与 macOS 的安装包独立发布。下载文件和升级标识沿用 CosmicVLLM。

The Linux release tracks model startup time, shows the active backend, routes requests to matching resident instances and estimates mixed GPU capacity. See [workstation measurements](docs/workstation-measurements.md) for the limits of the estimates.

### Linux 4.1.2 · 早期版本对照

On the same Linux host with Qwen3.6-27B Q4_K_M, the 4.1.2 backend returned the following rates in two 160-token responses per configuration. Rates use total response time. Mixed cards add capacity and can increase latency.

| GPU configuration | 4.1.1 tokens/s | 4.1.2 tokens/s |
| --- | --- | --- |
| Tesla V100 PCIe 32 GB | 30.49 / 30.48 | 30.51 / 30.52 |
| Tesla V100 PCIe 32 GB + RTX 4070 12 GB, layer split | 28.26 / 28.28 | 28.29 / 28.24 |

本次主要修复启动参数、组件校验和设备选择。两轮数据没有显示明显提速。旧版 35B MoE、125B MoE 的测试条件与最新工作站实测不同。比较时需匹配模型、量化、后端、显存、批次和计时口径。提示词处理速度不能作为逐字生成速度。

The earlier 35B and 125B figures used different configurations. See the workstation measurements above for the latest comparison. Compare matching models, quantizations, backends and timing methods. Prompt processing and output generation measure different phases.

## Choosing a backend / 如何选择引擎

Cosmic Factory manages local models and routes requests to compatible runtimes. A mode name alone does not identify the running backend. Record the actual process, model hash, quantization, context, device placement, memory, backend version and prompt before comparing results.

奇点工厂会根据硬件和模型选择推理后端。测试时请把首字等待、预填充、持续解码和端到端时间分开记录。显存够用时先测单卡，显存不足时再比较分层和多卡。双卡、投机解码或调节功耗都没有固定加速倍数。

| Backend | What to verify |
| --- | --- |
| llama.cpp | GGUF, GPU layers, CPU expert offload and tensor split |
| FreeToken | Supported weights, compiler and GPU compatibility, first successful generation, speculative token acceptance |
| Strata | Supported model family, memory required by the working set, CPU and GPU placement |
| vLLM | GPU architecture, kernel and weight support, concurrency and batch size |

The archived v4.0.1 figures use different hardware, runtime versions and offload settings. They are under review and should not be quoted as current speedups.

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
