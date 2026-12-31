[返回中文首页](../README.md) · [English home](../README_EN.md) · [逐步记录 / Per-step JSON](benchmarks.json)

# MAGI-2 Lightning · T8 | 同机实测 / Benchmarks

[v1.2.0 · 自动缓存与 FP8 / INT8](fitq-cache.md) · [Adaptive cache and projections](fitq-cache-en.md) · [JSON](fitq-120.json)

[v1.1.0 · FITQ 1.35 与计算精度 / Benchmarks and clips](fitq-precision.md) · [JSON](fitq-110.json)

## FITQ 2.25bpw · T8 与 WF / T8 vs WF

同一台 Windows 笔记本，同一块 NVMe。下表为单次实测，计时单位为秒。点击引擎名查看有声 MP4。

One run per configuration on a single Windows laptop and NVMe drive. Times in seconds. The engine names link to the original clips with audio.

| 引擎 / Clip | 注意力 / Attention | 全程 / Total | 8 步 / Steps | 第 2–7 步中位数 / Median 2–7 | 显存 / VRAM GiB | 工作集 / RAM GiB |
|---|---|---:|---:|---:|---:|---:|
| [T8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-t8-sage.mp4) | Sage Fine | **516.669** | **478.38** | 56.00 | 16.82 | 20.06 |
| [WF](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-wf-sage.mp4) | Sage Fine | 671.765 | 574.30 | 63.05 | 18.19 | 22.34 |
| [T8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-t8-sage-sol.mp4) | Sage + SOL | **491.496** | **454.15** | 52.43 | 16.78 | 20.09 |
| [WF](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-wf-sage-sol.mp4) | Sage + SOL | 645.524 | 518.50 | 55.50 | 18.15 | 22.24 |

| T8 相对 WF / T8 vs WF | 整段节时 / Total saved | 8 步节时 / Step time saved | 整段速度比 / Speedup |
|---|---:|---:|---:|
| Sage Fine | 155.096 s · 23.1% | 95.92 s · 16.7% | 1.300× |
| Sage + SOL | 154.028 s · 23.9% | 64.35 s · 12.4% | 1.313× |

[测试时使用的历史工作流 / Archived benchmark graphs](https://github.com/T8mars/Comfyui-Magi2-Lightning-T8/tree/v1.2.0/example_workflows/benchmarks) · [当前推荐工作流 / Current templates](workflow-images.md)

### 测试方法

- RTX 5090 Laptop 24 GB，64 GB 内存。ComfyUI 0.50.0、Python 3.12.13、PyTorch 2.13.0+cu130。Qwen3.5-27B-Q4_K_M、Turbo VAE、EAR VAE。相同倒茶提示词和种子 42，848×480，25 fps，目标 3 秒，无 LoRA 或插帧。
- 使用本地适配 FITQ 的 [WF-MAGI2 v4.1.0](https://github.com/Work-Fisher/WF-MAGI2/releases/tag/v4.1.0)。该版本原加载器无法直读本次 FITQ 分片。适配层复用 T8 的 FITQ 解码和旋转，保留 WF 采样、路由、缓存策略和分组矩阵乘法。这里只发布 T8 代码与测试结果。
- 两边都是 20 个视频和 135 个音频潜变量，共 32,070 个位置。T8 保留时间对齐的 78 帧，WF 导出 75 帧。整段从 ComfyUI 执行开始计到保存成功，不含服务启动和排队。8 步为插件逐步计时之和，包含权重读取和传输。WF 逐步精度为 0.1 秒。
- 全程 Sage 先测 T8。两边均运行文本编码，采样时共用同一份 T8 BF16 条件。混合档先测 WF，分别使用自己的编码结果。全程 Sage 共 320 次，混合档首尾共 80 次 Sage，中间 240 次 SOL。未回退。公开工作流连接常规编码器。
- T8 主机权重缓存 16 GiB，显存缓存自动，专家批量 / 分块为 32 / 1024。WF 使用自动缓存和 16 / 512。每次独立进程和编译缓存，关闭节点缓存，保留系统文件缓存，未锁频。显存为整卡采样峰值，工作集只计主进程，不含 WF 独立编码进程。
- 快速档有取舍。混合档采样期间，T8 整卡平均功率约 99.1 W，WF 约 87.6 W。系统 SSD 读取量约为 978.7 和 927.0 GB，含系统其他负载。该对比只评估速度和资源占用，两边均检查音视频完整性，未做画质排名。

### Method

- RTX 5090 Laptop 24 GB, 64 GB RAM, ComfyUI 0.50.0, Python 3.12.13 and PyTorch 2.13.0+cu130. Qwen3.5-27B-Q4_K_M, Turbo VAE and EAR VAE. Same tea prompt, seed 42, 848×480, 25 fps, 3 seconds requested. No LoRA or frame interpolation.
- The stock [WF-MAGI2 v4.1.0](https://github.com/Work-Fisher/WF-MAGI2/releases/tag/v4.1.0) loader could not read these shards. A local port used T8 FITQ decoding and rotation with WF’s sampler, routing, cache and grouped matrix multiplication. This repository ships T8 code and test results only.
- Both runs used 20 video and 135 audio latents with 32,070 positions. T8 retained 78 aligned frames. WF exported 75. Total time covers ComfyUI execution through save, excluding server startup and queuing. The eight step timers include reads and transfers. WF reports tenths of a second per step.
- T8 ran first in the Sage test. Both encoded the prompt, then sampled using identical T8 BF16 conditioning. WF ran first in the hybrid test, with each engine using its own conditioning. Sage ran for all 320 calls or for 80 calls at the endpoints with 240 SOL calls in between. No fallback occurred. The shared workflows use the normal encoder connection.
- T8 used a 16 GiB host weight cache, automatic VRAM caching and a 32 / 1024 expert batch / chunk size. WF used automatic caching and 16 / 512. Each run had a separate process and compiler cache. Node caching was disabled. OS file caches and GPU clocks were uncontrolled. VRAM is the sampled board peak. RAM is the main process peak working set, excluding WF’s encoder subprocess.
- In hybrid sampling, T8 averaged 99.1 W of board power vs 87.6 W for WF. System SSD reads were 978.7 vs 927.0 GB, including other system activity. All four outputs passed audio and video checks. We did not rank visual quality.

## INT4 ConvRot · 原版对照 / Original wrapper

另用 [原版 d175746](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/d175746d8b1dec6df2771ec699d4556c76f9d61e) 测试 256×144、2 秒、25 帧、种子 42，完整 8 步，dense 注意力，无 LoRA。相同输入、权重和解码设置。T8 使用[双盘读取](storage.md)，预先复制与校验时间另计。对较快基线为 **3.56×**，对有明显慢读的复测为 **5.62×**。仅报告整段比值，磁盘和缓存差异会影响结果。

A separate INT4 ConvRot test used the original wrapper at 256×144, 2 seconds, 25 frames, seed 42, 8 full steps, dense attention and no LoRA. Input, weights and decoding settings matched. T8 used two SSDs with one-time replication and verification excluded. The end-to-end ratio was **3.56×** against the faster baseline and **5.62×** against a repeat affected by slow reads. Storage and caching affect these figures.
