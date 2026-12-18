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

## 35B · 短问答、结构化输出与投机解码

在同一台 Windows 工作站上使用 RTX 3080 20 GB、128 GB 内存和同一份 Qwen3.6-35B-A3B UD-Q4_K_XL（22,853,663,008 字节）。FreeToken 0.2.2，Strata 控制器 0.2.31、计算核心 0.1.59。8K 上下文或 KV 预留，单请求，温度 0，先做算术热身。每组各题测一次，耗时从发送到流结束，排除加载。每题的输入长度在四组内一致。

| 运行顺序 | 后端 | MTP | 三道短题平均首字 | 短题平均用时 | 三道长题平均用时 | 长题平均全程 tok/s | 格式与内容检查 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | FreeToken | 关 | 1828 ms | 2.036 s | 4.616 s | 77.73 | 5/6 |
| 2 | Strata | 关 | 339 ms | 0.565 s | 10.420 s | 32.24 | 5/6 |
| 3 | Strata | 开 | 344 ms | 0.484 s | 7.638 s | 46.83 | 5/6 |
| 4 | FreeToken | 开 | 1819 ms | 2.028 s | 3.822 s | 95.88 | 5/6 |

短题包括库存、版本判断和订单数据。长题包括库存 CSV、节点 JSON 和中文说明。前两道长题四组均通过逐字段核对，分别产生 369 和 408 个 token。开启 MTP 后，两题合计耗时从 9.5293 秒降至 7.0922 秒（FreeToken），从 22.2643 秒降至 14.2344 秒（Strata）。自由写作时，FreeToken 的全程速度从 69.92 降至 68.34 tok/s。四组都在要求严格八行的说明中多出了七个空行。

这轮手工为 Strata 指定 MTP 或关闭投机，桌面版的默认请求为自动选择。两者可能使用不同的策略。测试顺序固定，未清理系统文件缓存，也没有测多用户并发。实际选择要看任务长度与首字延迟，避免为每条输入重启服务。

## 模式与实际运行核心

- Windows 与 Linux 上，超极速模式使用 FreeToken，适中模式对受支持的 GGUF 使用 Strata。超级压缩使用 Strata 时请求 512 token 预填充分块。strata-q36 0.1.59 的日志显示忽略 KV 参数，不能根据请求值推断已使用特定精度。
- Linux 的超级压缩也可使用匹配的旧版 KTransformers 服务。工厂先核对命令行接口、架构、配置、分词器与独立权重目录。指定 KT 且不匹配时报告原因。新版 SGLang 与 kt-kernel 需要单独适配，此轮没有 KT 速度数据。
- Mac 目录权重走 MLX。原生 GGUF 路径使用 llama.cpp。NVIDIA 的原生 vLLM 路径用于适配的 Safetensors。加载计划返回 backend_driver，实际状态返回 backend_name。
- 125B 的 499.74 秒是 Strata、DFlash2、8K、int8 KV 请求、PLE 表放入主存的组合，计时到模型列表首次可读。不能拿这个时长推断其他硬盘和缓存状态下的就绪时间。

## 加载剩余时间

初次按后端与权重大小粗估。若有可用的连续读取记录，按当前速度更新。相同配置后续取最近五次成功就绪耗时的中位数。首次 V100 编译与已有缓存分别记录。超出预估时继续显示状态，超时上限单独提示。进度条反映加载阶段，不能用它推算已读的权重字节。

在 V100 32 GB、27B Q4_K_M、4K 上下文的独立环境中，首次 CUDA 编译的初始估计为 256 秒，实际就绪 253.72 秒。有编译缓存且没有热启动记录时估计 35 秒，实际 7.11 秒。读取历史后估计 8 秒，实际 7.25 秒。三次都在就绪后完成算术请求。单机样本不足以保证其他设备的误差。

FreeToken 关 MTP 的 35B 测试中，第 65.85 秒能列出模型，第 338.93 秒首次采样到健康状态正常，第 342.27 秒才收到第一个完整正确的热身回答。工厂在加载时检查健康状态、模型列表和 FreeToken 的服务就绪日志。就绪计时不包含用户第一条请求。

## 4.1.3 · 两个实例怎样配合

同一个模型可以在资源足够的独立设备上分别加载到 Strata 和 FreeToken。两份权重都占用资源。桌面对话框可以点选目标实例。API 在同一台工厂的已就绪实例中按请求选择，单次生成由一个实例完成。它不会根据问题字数猜测回复长度，也不会切换正在生成的回答。

| 请求方式 | 路由规则 |
| --- | --- |
| 不加请求头 | 保留原来的模型路由 |
| `X-Cosmic-Workload: short` | 优先选择同一模型的 Strata 实例 |
| `X-Cosmic-Workload: long` | 优先选择同一模型的 FreeToken 实例 |
| `X-Cosmic-Slot` | 使用工厂返回的精确实例 ID，不能与任务类型同时指定 |

适用于 `/v1/chat/completions` 和 `/v1/messages`。请在请求体中指定模型库 ID。优先实例缺席或上下文小于主实例时，保留匹配的主实例。显示名指向不同模型时要求指定实例。指定实例不可用时返回 503。接口路由已用模拟后端测试，两引擎同时驻留时的延迟和资源开销仍需实机测量。

## 4.1.3 · 计算器误差

对照 13 组已有的单请求记录，以每组两道题的引擎自报解码速度均值为参照。每组等权，误差取估计值与实测值的差除以实测值。旧版为 0fd63fa。未记录内存通道数的配置按四通道估计。这些数据参与了校准。平均绝对百分比误差由 25.07% 降至 13.21%，13 组中有 10 组绝对偏差在 20% 内。表中速度单位为 token/s，未计入加载时间和首字延迟。

| 显卡与主存 | 权重 | 引擎 | 旧版 | 新版 | 实测解码 | 新版偏差 |
|---|---|---|---:|---:|---:|---:|
| 3080 · 32G | Qwen3 1.7B | llama.cpp | 321.0 | 321.0 | 233.45 | +37.5% |
| 4070 · 62G | Qwen2.5 1.5B | FreeToken | 275.8 | 275.8 | 376.19 | -26.7% |
| 3080 · 128G | Qwen3.6 35B A3B | Strata | 67.8 | 64.5 | 51.75 | +24.6% |
| 3080 · 128G | Qwen3.6 35B A3B | FreeToken | 97.0 | 88.3 | 108.07 | -18.3% |
| 3080 · 128G | Qwen3.6 35B A3B | llama.cpp | 28.3 | 40.9 | 49.74 | -17.8% |
| 3080 · 32G | Qwen2.5 7B | llama.cpp | 115.4 | 115.4 | 100.68 | +14.6% |
| 3080 · 128G | Qwen3 1.7B | llama.cpp | 321.0 | 321.0 | 288.53 | +11.3% |
| V100+4070 · 62G | Qwen2.5 1.5B | llama.cpp | 320.5 | 225.0 | 212.93 | +5.7% |
| 4070 · 62G | Qwen2.5 1.5B | llama.cpp | 275.8 | 275.8 | 263.07 | +4.8% |
| 3080 · 128G | Qwen2.5 7B | llama.cpp | 115.4 | 115.4 | 120.59 | -4.3% |
| V100+4070 · 62G | Qwen3.6 27B | llama.cpp | 32.5 | 29.3 | 30.11 | -2.7% |
| V100 · 62G | Qwen3.6 27B | llama.cpp | 38.4 | 33.2 | 32.63 | +1.8% |
| V100 · 62G | Qwen2.5 1.5B | llama.cpp | 353.1 | 216.2 | 212.49 | +1.7% |

125B 的 GSQ-RCO Q2_0 文件为 66,423,878,624 字节，约 61.86 GiB。相同参数量、不同量化文件可能相差数十 GiB。该变体作为额外参考，3080 20 GB、128 GB 内存、8K 上下文的 llama.cpp 自动分层估计 17.2、实测 15.78，Strata 估计 82.7、实测 79.15。启用不同的投机解码、缓存或磁盘后，速度会变化。公式不计入未经同机验证的 GPU Unlock 加成。可用磁盘按单个卷计算。实际并发上限还受运行时、后台占用和驱动影响。
