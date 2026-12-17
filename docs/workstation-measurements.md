# Cosmic Factory · 工作站实测 / Workstation measurements

2026-12-18 · 单请求延迟和吞吐 / single-request latency and throughput

本页记录独立后端和工厂接口的运行数据。实际产品应先确认运行中的进程、模型与分层计划。两道题不足以衡量输出质量或多用户吞吐。

These are measurements of specific runtime configurations. The Windows runs used local engine endpoints. Linux API runs used the Factory gateway in process with a live HTTP inference server. Serving overhead, context limits, caching and hardware placement can all change the result.

## Windows · RTX 3080 20 GB

Dual Xeon E5-2682 v4, 128 GB RAM, driver 621.40. llama.cpp b12282, FreeToken 0.2.2, Strata engine 0.1.59. Same GGUF files within each model group. Context or reserved KV capacity 8192, temperature 0, thinking requested off, serial requests capped at 256 output tokens. After a short arithmetic warm-up, we measured A and B once each, excluding repeated prompts. Each backend kept its own chat template and cache behavior.

A. 用中文简明列出大语言模型推理优化的 5 个关键技术点（如 KV Cache 压缩、投机解码、MoE 专家缓存等），每点两句话。

B. 请用中文为开发者列出十个检查点，逐条解释怎么判断一个本地推理模型是否正在使用显卡，每条至少四十字，不要概括。

首字取首个含正文或推理文本的流式块。解码取输出数减一除以首块到流结束的时间。全程取输出数除以请求总时长。两项速度均排除模型加载。TTFT measures time to the first nonempty text chunk. Decode approximates tokens after that chunk per second. End-to-end includes TTFT and excludes model loading.

| Model and backend | TTFT ms A / B | Decode tok/s | End-to-end tok/s | Output tokens |
| --- | ---: | ---: | ---: | ---: |
| 35B llama.cpp auto | 1114.0 / 667.3 | 50.61 / 48.86 | 40.54 / 43.49 | 223 / 256 |
| 35B llama.cpp tuned | 1201.7 / 688.0 | 52.86 / 59.14 | 41.2 / 51.2 | 221 / 256 |
| 35B Strata | 530.9 / 376.6 | 48.26 / 54.8 | 43.59 / 50.9 | 230 / 256 |
| 35B FreeToken MTP on | 1945.5 / 1847.3 | 92.18 / 123.91 | 49.3 / 65.55 | 205 / 256 |
| 35B FreeToken MTP off | 1910.1 / 1815.1 | 97.39 / 130.57 | 53.87 / 67.94 | 229 / 256 |
| 125B llama.cpp CPU experts | 7029.8 / 3966.5 | 6.87 / 8.34 | 5.8 / 7.41 | 256 / 256 |
| 125B llama.cpp auto | 3791.7 / 1636.5 | 15.26 / 16.3 | 12.49 / 14.81 | 256 / 256 |
| 125B Strata DFlash2 | 789.9 / 701.7 | 78.35 / 80.08 | 63.3 / 65.87 | 256 / 256 |

**Qwen3.6-35B-A3B UD-Q4_K_XL.** The tuned llama.cpp run used 99 GPU layers, 12 CPU expert layers and 12 threads. FreeToken with MTP off delivered the highest mean end-to-end rate here, about 1.45× the llama.cpp automatic run. Strata returned the first text sooner. The runs were sequential, with varying output lengths.

**Qwen3.8 Flash Next GSQ-RCO Q2_0.** Strata took 499.74 seconds before listing the model, including host memory preparation. Its peak observed GPU memory was 18,812 MiB, compared with 18,368 MiB for automatic llama.cpp and 4,182 MiB for all CPU experts. The CPU-heavy configuration understates llama.cpp performance. File cache state differed between launches.

**7B 分层对照。** Qwen2.5-7B-Instruct Q4_K_M 的第二题都生成 256 token。同一台 32 GB 内存、3080 20 GB 的电脑上，29 层驻卡用时 2.79 秒，14 层驻卡用时 37.12 秒。128 GB 机相应为 2.17 和 27.16 秒。两机的驱动、负载和后端版本有差异。另测 vLLM 0.29.0 的 7B AWQ-Marlin，解码 126.82 和 127.04 token/s。权重格式不同，不能直接排名。

## Linux · V100 PCIe 32 GB + RTX 4070 12 GB

Ubuntu 22.04.5, 62 GiB RAM, driver 580.196.07. Factory 4.1.2, llama.cpp, context 4096, temperature 0. Mean end-to-end output rates from two 96-token responses per row after warm-up.

| Model | V100 | RTX 4070 | V100 + RTX 4070 |
| --- | ---: | ---: | ---: |
| Qwen3.6-27B Q4_K_M | 29.14 | — | 27.55 |
| Qwen2.5-1.5B Q4_K_M | 199.33 | 246.77 | 200.40 |

Both split configurations used memory on both cards. The fastest single card was quicker for these prompts. We did not run a controlled GPU Unlock comparison.

在另一组 1.5B、4070、4K 上下文的测试里，FreeToken 0.2.5 显式单用户配置将就绪显存由 10,624 降到 1,536 MiB。两题接口全程均值由 260.87 到 263.74 token/s。该设置限制一个并发请求。实际推荐取决于上下文和并发需求。
