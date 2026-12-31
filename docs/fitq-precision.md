# FITQ 1.35 · 计算精度 / Projection precision

[中文首页](../README.md) · [English home](../README_EN.md) · [v1.2.0 · FP8 成片](fitq-cache.md) · [FP8 clips](fitq-cache-en.md) · [7 workflows](workflow-images.md) · [逐步计时 / Per-step data](fitq-110.json)

## 先试 82 号 / Start with 82

在本机 480p、5 秒、8 步文戏中，1.35 的 INT8 采样用时从 **665.3 秒降到 592.1 秒**，省时 **11.0%**。

1. 按[模型目录](model-layout.md)放好共享组件与 1.35bpw 分片，把 [82](media/workflows/82.png) 拖入画布。原生 KSampler 和双图参考可用 [86](media/workflows/86.png)。
2. 保持提示词和种子不变。将 `dense`、`experts` 同时设为 `bf16` 可作原生投影对照。若更看重首尾细节，可选 `middle`。只需快速预览时可使用 [91](media/workflows/91.png)。
3. 运行时检查报告中的实际命中和回退次数。`fast_grouped_mm` 保持开启，`int4_kernel` 选 `auto`。加速可能改变画面和声音。

Keep the prompt and seed fixed. Set both projections to `bf16` for a baseline and `middle` for BF16 endpoints with accelerated middle steps. Use 86 for KSampler or 91 for Sage + SOL. Check the execution report for fallbacks. Older IDs in timing tables refer to previous releases.

| 参数 / Setting | 建议 / Behavior |
|---|---|
| `dense` | `bf16` / `int8` / `fp8`，稠密投影按行缩放。Row scaling for accelerated dense projections. |
| `experts` | INT8 支持 1.35 和 2.25，FP8 专家仅 1.35。INT8 supports both variants. FP8 experts require 1.35. |
| `window` | `all` 尝试加速每一步。`middle` 在 8 步中仅尝试第 2 至 7 步。Use `middle` to accelerate steps 2–7 of eight. |
| `qk_rope` | `auto` 复用已有 QK 归一化与 RoPE 融合。`torch` 关闭此融合以便复核。Use `torch` to disable this existing fusion for comparisons. |

[![82 · FITQ 1.35 INT8](media/workflows/82.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png)

## 480p · 5 秒同机对照 / Matched 5-second test

| FITQ · 5 s | 采样前 / Before (s) | 8 步 / Steps (s) | 全程 / Total (s) | VRAM (GiB) | 读取 / Reads (GB) |
|---|---:|---:|---:|---:|---:|
| [2.25 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-5s.mp4) | 24.1 | 687.3 | 725.3 | 6.465 | 991.8 |
| [1.35 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-bf16.mp4) | 57.6 | 665.3 | 737.0 | 5.858 | 580.1 |
| [1.35 · INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-int8.mp4) | 27.7 | 592.1 | 634.4 | 6.015 | 580.3 |

同一台 RTX 5090 Laptop 24 GB，64 GB 内存，单 NVMe，Windows，PyTorch 2.13.0 + CUDA 13.0。848×480、20 fps、种子 42、Sage Fine、完整 8 步、全量路由、无 LoRA。权重缓存为主机 4 GiB、显存 0 GiB，PyTorch 分配器限额 10.5 GiB。显存为整卡采样峰值。每档独立进程和编译缓存，各跑一次。未在实体 12 GB 卡或 32 GB 内存电脑上验证。

- **只换模型**。1.35 的分片读取量减少 41.5%，完整 8 步用时减少 3.2%。两档仍有 41,693 个 token。分片读取累计耗时从 201.5 秒降至 125.0 秒，读取、搬运和推理存在重叠。
- **同一 1.35 模型开启 INT8**。采样速度为原来的 1.12×，整段用时减少 13.9%。原生组文本编码启动较慢，整段差距含这部分影响，判断算子收益优先看 8 步。两组均包含首步编译，每次图形与声音可能不同。
- **实测范围**。1.35 整片对应 71 和 82。FP8 与首尾保留工作流在本次发布表中只列功能与验证范围。测试过程中存在后台下载、文件校验或 CPU 测试，少量差异可能来自系统负载。

One RTX 5090 Laptop 24 GB, 64 GB RAM, one NVMe SSD, Windows and PyTorch 2.13.0 + CUDA 13.0. Each run used 848×480 at 20 fps, seed 42, Sage Fine, eight full steps, full routing and no LoRA. Host weight cache 4 GiB, VRAM weight cache 0 GiB, PyTorch allocation limit 10.5 GiB. VRAM is the sampled board peak. One fresh process and compiler cache per run. Physical 12 GB GPUs and 32 GB RAM systems remain untested.

Switching models cut shard reads by 41.5% and sampling time by 3.2%. Both ran 41,693 tokens. Staged reads fell from 201.5 s to 125.0 s and overlap computation. On 1.35, INT8 delivered 1.12× sampling speed and 13.9% less total time. The slower BF16 text startup affects total time, so compare the eight steps first. Compilation is included. Background downloads, verification or CPU tests can affect single runs. This table measures 71 and 82. FP8 and protected-endpoint presets have separate validation coverage. Both audio and video may change.

### 画面差异 / Visual comparison

逐帧解码 1.35 的两段同种子样片，100 帧平均亮度 SSIM 为 **0.943**。按 RGB 亮度系数 0.299 / 0.587 / 0.114、11×11 高斯窗、σ 1.5 计算，忽略边缘 5 像素。相似度只描述这一对画面的差异，无法评价口型、动作正确性或其他场景的画质。可点击表格中的样片链接比较原声与画面。

The two 1.35 clips averaged **0.943** luminance SSIM over 100 corresponding frames, using RGB luma coefficients 0.299 / 0.587 / 0.114, an 11×11 Gaussian window at σ 1.5 and a five-pixel crop. This measures similarity on one pair. Inspect the linked clips for motion, speech and lip sync.

## 2.25 · 早期原型 / Earlier prototypes

| 测试 / Case | 缓存 / Host | BF16 全程 / Total | INT8 全程 / Total | 节时 / Saved |
|---|---:|---:|---:|---:|
| 5 s · Sage | 8 GiB | 605.11 s | 564.77 s | 6.7% |
| 10 s · Sage | 4 GiB | 1438.60 s | 1253.91 s | 12.8% |

5 秒采用早期 INT8 原型，未融合专家选行与激活量化。10 秒采用后续融合版，BF16 对照的最后两步与后台文件校验重叠。两组均为实验时记录。5 秒未限定分配器，10 秒限额 10.5 GiB。独立切换 Sage + SOL 的 4 GiB 缓存测试中，BF16 5 秒从 725.31 降至 689.15 秒，10 秒从 1438.60 降至 1405.67 秒。各项提升不可相乘。

The 5-second prototype predates fused expert input quantization and used the full device budget. The 10-second prototype added that fusion with a 10.5 GiB allocator cap. File verification overlapped the last two baseline steps. In separate 4 GiB cache tests, switching BF16 from Sage to Sage + SOL changed 5-second totals from 725.31 to 689.15 s and 10-second totals from 1438.60 to 1405.67 s. These ratios cannot be multiplied.

## GPU 算子测试 / GPU microbenchmarks

| 算子 / Operation | 样本 / Cases | 计算比值 / Speed ratio |
|---|---:|---|
| 1.35 稠密投影 / Dense projection | 24 | BF16 → INT8 2.96× · FP8 1.87× |
| 1.35 专家投影 / Expert projections | 28 | BF16 → INT8 2.08× · FP8 1.59× |
| 2.25 专家投影 / Expert projections | 14 | BF16 → INT8 1.90× |
| INT8 选行与激活量化融合 / Fused gather and activation quantization | 42 | INT8 → fused INT8 1.21× |
| QK 归一化与 RoPE / Existing QK norm + RoPE | 4096 rows | PyTorch 3.927 ms → fused 0.232 ms |

矩阵测试用真实权重与随机激活，按各组耗时合计求比值。稠密层使用预转换权重。QK 融合沿用此前路径，8 个形状与对照结果一致。算子用时不能代表成片速度。INT8 已在 SM80、86、89、90、120 离线编译。FP8 专家路径仅在 SM89、120 尝试。实机为 SM120。

Projection tests use real weights, synthetic activations and ratios of summed times. Dense weights were prepared ahead of time. The existing QK fusion matched the reference on eight cases. These timings apply only to individual operations. INT8 compiled offline for SM80, 86, 89, 90 and 120. FP8 experts target SM89 and 120. Physical testing used SM120.
