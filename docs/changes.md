# 来源与改动

## MAGI-2 Lightning · T8 v1.3.2

感谢 [PR #1](https://github.com/T8mars/Comfyui-Magi2-Lightning-T8/pull/1) 提供实现和 Linux GPU 实测。

- Windows 与 Linux 共用的专家缓存改用 NumPy 复制，较大的连续数据可以分到多个线程。Windows 保留原来的文件读取方式。
- Linux 默认优先并行直读主干、专家和文本编码器，磁盘不支持时自动回退。容器预算计入活跃和非活跃的干净文件缓存，扣除等待写盘和正在写回的数据。
- 兼容缺少 `backend` 参数的旧版 safetensors，避免为每个模型分片重复尝试不支持的调用。
- [Linux 自检](linux.md) 对比自动读取和普通读取的实际字节，同时检查第二轮缓存命中。八份工作流和 LoRA 参数保持不变。

Both platforms can copy large expert ranges in parallel. Linux now queues reads for core weights, experts and text encoding. Its memory budget accounts for clean file cache and reserves space for pending writes. The [CPU check](linux.md#english) verifies the selected reader and cache hits on the model volume. All eight workflows keep their existing settings.

### Windows 97 号回归 / Windows regression

在 RTX 5090 Laptop 24 GB、64 GB 内存和本地 NVMe 上，用 PR #1 的 [c180eb3](https://github.com/T8mars/Comfyui-Magi2-Lightning-T8/commit/c180eb3d810f5c341da3934665bbc3f2b76dc64b) 跑了原版 97 号一次。PyTorch 分配上限设为 10.5 GiB，内存缓存自动，显存缓存为 0。FITQ 1.35bpw，848×480，5 秒，20 fps，完整 8 步，种子 42，无 LoRA。

| 指标 / Metric | 同机历史样片 / Earlier run | PR #1 |
|---|---:|---:|
| 整条工作流 / Total | 600.82 s | 628.16 s |
| 采样 / Sampling | 561.82 s | 586.82 s |
| 专家常驻 / Resident experts | 15.84 GiB | 13.33 GiB |
| 累计命中 / Cache hits | 110.61 GiB | 93.22 GiB |
| 进程工作集峰值 / Peak working set | 27.70 GiB | 25.20 GiB |

确认执行了并行复制和缓存命中回填。两份成片解码后，100 帧画面与 44.1 kHz 双声道音频一致。历史样片来自早期 97 号测试，未重跑 v1.3.1。可用内存和读盘状态不同，本次总耗时增加 4.55%，无法单独衡量并行复制的速度收益。

One Windows run of workflow 97 exercised parallel copying and cache reuse across 36 layers. All 100 decoded frames and stereo PCM matched the earlier sample. This run took 4.55% longer with less RAM available to the cache. The reference is a historical run on the same machine. Storage conditions and cache budgets differed, so the timing cannot isolate the cost of the copy change.

## MAGI-2 Lightning · T8 v1.3.1

新增 [103 号工作流](dmd2.md)，使用 FITQ 1.35bpw、DMD2 v4 g0120、强度 1.0、6 步和自动专家缓存，默认生成 5 秒高速对打。权重单独下载。原有七份模板保持不变。

New workflow 103 uses FITQ 1.35bpw, DMD2 v4 at strength 1.0, six steps and adaptive caching. It generates a five-second sparring clip. Download the adapter separately. The other seven templates are unchanged.

## MAGI-2 Lightning · T8 v1.3.0

- [Linux FITQ 自动缓存](linux.md)支持按需读取、命中统计、低显存逐头分配和可见容器内存限制。旧工作流的 `windows_nvme` 在 Linux 上也可走 `pread`。Windows 沿用原读取方式。
- [七份中文推荐工作流](workflow-images.md)保留原文件名，加入设备建议、中文控件和用法。需要 API 时可单独导出。自建工作流不自动改名。
- [DMD2](dmd2.md)支持修订版 v3 和实验版 v4。只对哈希完全匹配的首发 g0042 原文件跳过四层适配权重。默认关闭。

Linux gains adaptive FITQ caching with cgroup-aware limits, per-head staging and cache diagnostics. Seven Chinese templates replace the old presets. API export is optional. The LoRA downloader supports revised v3 and experimental v4. Only the exact original g0042 file gets the four-layer correction. No adapter is enabled by default.

## MAGI-2 Lightning · T8 v1.2.0

新增按可用内存调节的分片 FITQ 专家缓存，可在采样步间释放专家，原工作流默认设置不变。加入 92–98 工作流及可导入 PNG、[配置与实测](fitq-cache.md)和三条 1.35 投影精度原片。

Adds adaptive caching of sharded FITQ experts, pressure relief between steps, workflows 92–98 and importable PNGs. Existing graph defaults are unchanged. See the [measurements and clips](fitq-cache-en.md).

## MAGI-2 Lightning · T8 v1.1.0

新增可选 FITQ 计算精度节点，支持 INT8 / FP8 投影、专家选行与激活量化融合、首尾原生投影和 QK 融合开关。保留现有工作流默认值。加入 82–91 号画布、接口图、可导入 PNG 与 [1.35 实测](fitq-precision.md)。

Adds independent INT8 / FP8 projection controls, fused expert gather and activation quantization, optional BF16 endpoints and a QK fusion switch. Existing workflow defaults are unchanged. Includes templates 82–91, API graphs, importable PNGs and [1.35 results](fitq-precision.md).

## MAGI-2 Lightning · T8 v1.0.0

T8 在 [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/d175746d8b1dec6df2771ec699d4556c76f9d61e) 的基础上独立修改。此版本增加 FITQ 1.35bpw 分片识别、解码内核、按层读取、Windows 主干读取窗口、分片校验和 11 条示例。保留 FITQ 2.25bpw 和 INT4 ConvRot 路径。示例视频来自本地文本生成，许可限制同样适用于输出。

T8 independently modified the linked wrapper. This release adds experimental FITQ 1.35bpw decoding, layer streaming, bounded Windows core reads, shard verification and 11 examples. The existing FITQ 2.25bpw and INT4 ConvRot paths remain available. The MAGI license also covers use of the generated examples.

[同机测试 / Benchmarks](validation.md) · [许可 / License](../LICENSE) · [归属 / Attribution](../THIRD_PARTY_LICENSES.md)

## 引擎与工作流

- 在 RTX 5090 Laptop 测试 848×480 长序列。SM120 设备的 FITQ 流式低显存档在符合条件时可自动使用 512 个位置的投影块，专家分批和缓存仍受各自上限约束。要求 78,600 至 83,000 个位置、留给运算至少 10.25 GiB，保留手工设置的小分块。其他设备沿用原计划。
- 长序列计算的选择依据是抽样注意力误差和 GPU 用时。固定 200 个条件位置，使用 FITQ 真实权重的第 1、3 层，分别抽取 64 个视频查询，保留全部键。5 秒长度时，Sage Fine 的相对 L2 误差约 0.39% 与 0.87%，SOL 阈值 0 约 9.25% 与 4.67%。10 秒长度对应约 0.34% 与 0.82%，SOL 为 9.14% 与 3.98%。这些数值描述同层输出与 FP32 的差距，不能推导最终视频质量。

- 64–69 默认使用覆盖全部键的 Sage Fine，保留可选 SOL。Windows NVMe 的单镜完整路由在长序列下增加按专家顺序的 FP32 加权求和。存不下所有路由项时分块累加，减少并发写入同一位置引起的结果波动。

- 新增 `fitq_stream` 供 64 和 65 使用。按层交替读取 FITQ 主干，两个读取窗口占用用户设置的内存缓存额度。支持时，常驻 BF16 张量以逐位验证后的内存包保存。路由专家仍取自原始 FITQ 分片。SM120 可在长序列、低缓存且剩余显存充足时扩大处理块并合并跨头预取。
- 双盘 FITQ 的副本变慢时，降低向副盘派发读取的频率。短时抖动后先探测小批量，当连续慢读时逐步延长等待。真实读取失败后保留较长保护，由主盘继续提供权重。

- 新增 64 到 69 共六条 848×480 工作流。分别为 FITQ 低显存、FITQ 均衡和 INT4 均衡提供 5 秒、10 秒入口。增加实验性 20 fps 的联合时钟和末端裁切。采样、原生视频及音频解码、自定义高级采样和同帧率细化共享目标帧数。
- 参考 [WF-MAGI2 实测中的分步注意力与 20 fps 设置](https://github.com/Work-Fisher/WF-MAGI2/blob/d9bd40f0a0632b6187301ba97a1b3c1e84609b80/docs/benchmarks.md)，沿用本项目的独立 Sage 和 SOL 实现。新策略按序列和实际采样步切换，端点保持全键覆盖。不同硬件、素材和启动状态的时间应分别看待。

- 新增「指定分镜种子」和示例 63。允许将不连续的种子合批，也可用 `-` 保留某一镜的连续编号。同镜多档、选择输出和分镜缓存使用原始镜头的实际种子。已有工作流保持原样。

- 增加可选的 `MAGI2_T8_AUTO_IO`。可在同一实例按模型切换 INT4 常用行、FITQ 镜像和混合精度并行读取。原有单独配置方式继续有效。

- 修复 FITQ 和混合精度在首层才创建批量缓存时报告的字节数及命中数为零的问题。重复使用缓存时只计入本次新增部分。

- 修复多个模型目录含同名 Qwen 权重时，自动选择被目录别名前缀改变的问题。保留显式选择和文件头检查。
- 添加两种可选的双盘读取方式。相同 FITQ 分片可按实际速度动态分工。混合 INT4 与 FITQ 时可独立预取两个精度的专家，并在同一头内按原顺序归约。两项均默认关闭。

- Windows NVMe 预取模式下，在分配模型缓存前复用分片读取句柄，用完关闭。采样报告分开显示进程提交量、工作集、内存与显存缓存，并区分本次新峰值和层间观测值。

- 48、49 增加可选的逐专家精度选择。默认关闭。每个镜头独立排序，按同一顺序合并 INT4 和 FITQ 分支，分别报告处理分支数和读取量。
- 48、49 增加开头使用 INT4 的轮数与固定保留层，默认行为不变。分别管理两种行宽的缓存，核对实际计算采用的专家格式，并将精度选项纳入分镜、续跑与模型复用条件。

本节点包修改自 [mesmerlord/ComfyUI-MAGI2Wrapper 的 d175746](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/d175746d8b1dec6df2771ec699d4556c76f9d61e)，保留了其基于 Sand AI MAGI-2 的权重格式、模型定义、编解码器和部分调度代码。Tensor 接口及多参协议沿用原项目，节点 ID 带 T8 前缀。请在同一条工作流中使用 T8 的成套自定义节点。

参照 [Tela 的 29c3e3c](https://github.com/sfumato-ai/tela/tree/29c3e3c409b9ad035fcbc46abf983beafbc3ade6) 的分层流式思路进行独立实现。当前引擎为 Python / PyTorch / Triton 和可选 C++，未集成 Tela 的二进制、源码或 H3 权重。

参考 [LightX2V 对 MAGI-2 的优化文章](https://light-ai.top/LightX2V-BLOG/posts/MAGI-2-Inference-Optimization/) 的多模态保护、分块筛选、吸收项修正与权重预取思路。独立实现可选 BF16 稀疏计算，并加入首帧保护与整块均值补偿。未打包 LightX2V 的 H100 内核。外部 SageAttention 2 通过 Python 接口调用，内置的 [SageAttention Triton](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/triton) 按 Apache 2.0 许可改造。来源与变更见[第三方说明](../THIRD_PARTY_LICENSES.md#sageattention)。

另参考 [上游 175bce2](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/commit/175bce2722ab664a96a5e7b2738b27c24d9c2ac0) 的 [SwiGLU-535](https://huggingface.co/mesmertech/MAGI-2-SwiGLU-535) 专家格式，适配了 `download.py`、`backend/weights.py`、`backend/unpack.py`、`backend/stream.py`，另加入 `backend/t8_535.py` 做形状校验和分块解码。主测试仍使用 INT4 ConvRot。样本验证的覆盖范围见[验证记录](validation.md)。

## 变更文件

- `t8_win_maps.py` 控制 Windows 下 FITQ 主干的私有映射范围，加载器与批量传输共用字节布局。模型文件以只读方式打开，写入映射只影响进程内的副本。
- `t8_row_blocks.py` 增加相邻专家缓存实验。内存缓存和副盘副本分别可选，原有选行策略仍为默认。改变映射或连续区间设置后不沿用旧缓存。

| 文件 | 修改内容 |
| --- | --- |
| nodes.py | T8 节点注册、路径、显存检查、多种子采样、控制项及运行报告 |
| backend/t8_checked_fusion.py、t8_mhc.py、t8_qkv.py | 仅在实测环境自动启用的算子合并。首次处理相应形状时抽样核对原算子，再决定是否采用 |
| backend/t8_win_memory.py、weights.py | Windows 上结合可提交内存与剩余物理内存限制缓存的增长，保留只读文件预取策略 |
| backend/t8_fitq_gate.py | FITQ 专家投影之间合并门控与带符号的正交变换，保留 BF16 中间舍入 |
| backend/t8_comfy_io.py | 将 MAGI 的 Qwen、音视频潜变量和双 VAE 接入 ComfyUI 自带文本编码、模型侧 LoRA 和解码节点，保留 T8 分片管理及联合求解 |
| backend/t8_branch_sum.py、t8_layer_cache.py、t8_row_pool.py、t8_dma.py | 可选有序累加、预加载模块复用、行缓存槽位轮换、驱动批量复制实验 |
| backend/t8_guided_routing.py | 按层、模态与去噪阶段分配路由预算的实验代码 |
| backend/weights.py | Windows 并行分片直读、对齐缓冲与回退、两批预取、缓存规划和内核设置 |
| backend/memory.py | 可用空间充足时对短片放宽专家批量上限 |
| backend/stream.py | 融合 INT4 投影、共享输入旋转、稀疏区间、跨头路由计数、按种子隔离注意力及条件缓存 |
| backend/data_proxy.py | 多种子共享序列与时间编码 |
| backend/media.py、backend/ear_vae.py | 分镜先集中解码画面再集中解码音频，解码器仅在本次调用中复用，各自保留裁切长度 |
| backend/t8_media_cache.py、backend/t8_vision_cache.py | 工作流 61 在 CPU 缓存中分开保存 Qwen 视觉特征、Wan 图像与视频潜变量和 EAR 声音潜变量。每次按新顺序计算音画对应关系 |
| backend/t8_step_cache.py、backend/t8_shot_cache.py、backend/sampler.py | 工作流 62 比较完整与分组计算时，按整批输入复用相同的模型输出。只有开启复用并设置容量后才保留 CPU 副本，采样报告分开统计实算和命中 |
| backend/t8_unmap.py | Windows NVMe 下逐层释放专家映射，保存已校验的文件偏移，失败时按需读回对应区间 |
| backend/sampler.py | 批量联合采样、预测步骤、进度、计时与内核统计 |
| backend/t8_attention.py、backend/t8_sparse_select.py、backend/t8_sparse_kernel.py | 注意力分发、稀疏块筛选与均值补偿、独立 Triton 内核和外部 SageAttention 2 接口 |
| backend/t8_qk.py | 本地 INT8 查询和键、BF16 值、键中心化、吸收项修正和稀疏质心补偿 |
| backend/t8_sage*.py | 内置 Sage INT8 QK / FP16 PV、逐头吸收项修正、音频文本保护、长序列查询分窗与可选的视觉残差正交变换 |
| backend/t8_sol.py | 根据 [Sol-Attn](https://nvlabs.github.io/Sana/Sol-Attn/) 分块筛选原理独立实现 MAGI 的分组查询和多模态保护 |
| backend/t8_io.py、backend/t8_overlapped.py、backend/t8_ahead.py | Windows 异步直读、取消回退、跨注意力与专家计算的提前传输 |
| backend/t8_lora.py、backend/t8_model_bridge.py、backend/t8_lora_runtime.py | 原生 MODEL 桥、LoRA 格式与三模态校验、跨步复用低秩因子、ConvRot 旋转基修正及投影增量 |
| backend/t8_resume.py | 可选的 full 模式本地断点，按输入、模型和适配器区分，成功后清除 |
| tools/download_lora.py、tools/convert_lora.py、tools/check_lora.py | 可选 DMD2 下载、原生键名转换、对照 ComfyUI 官方 LoRA 加载器 |
| backend/qwen_gguf.py、backend/text.py、backend/t8_qwen_io.py | 接入 Triton 和 AVX2 四种 GGUF 解包路径、逐层读取与多模态位置编码 |
| backend/t8_prompt_batch.py、backend/t8_sequence.py | 多行提示共享 Qwen 权重与公共视觉编码，分镜各自保留条件、坐标和注意力范围 |
| backend/t8_prompt_cache.py、backend/t8_vae_session.py | 复用相同提示词的 Qwen 特征，允许多条分镜共享由 ComfyUI 管理的视频和音频解码器 |
| backend/t8_refmod.py | 对接 [MAGI-2 RefMods](https://github.com/Hearmeman24/MAGI-2-RefMods/blob/main/refmod.py) 的 magi2-refmod-1 交换格式，支持顺序选图、配对追加和本地另存 |
| backend/t8_time.py、backend/t8_solver.py | 可选的分组时间预测、对音频和视频分别积分、首帧固定、求值次数和物理读取轮次记录 |
| backend/t8_routing.py、backend/t8_gather.py | 按分镜独立计算筛选预算，跳过无请求的专家，保持投影的累加次序 |
| backend/t8_cache_io.py、backend/t8_hot_rows.py、backend/t8_ram.py、backend/t8_entropy.py | 对齐读取、首步高频专家缓存和可选的 RAM 无损压缩 |
| backend/t8_pack.py、backend/t8_stripe.py、native/win_io.cpp | 本地实验用的无损专家打包、双盘读取和 Windows 异步读取实现 |
| native/convrot.cpp、native/gguf.cpp | 新增 AVX2 CPU 解包源码及在本机编译的选项 |
| download.py、requirements.txt | 插件内默认路径、Q4_K_M 默认文本编码器与下载依赖 |
| tests/test_cache.py、tests/test_session.py、tests/test_references.py、tests/test_download.py、tests/test_encoders.py | 适配批量调用、节点映射和下载选项，隔离本地已安装权重 |
| README.md、.gitignore | T8 用法、仓库边界与限制 |

新增 t8_refs.py、backend/t8_*.py、tests/test_t8_*.py、tools、example_workflows 和文档。其余沿用文件保留来源与许可声明。

## 示例和模型

- [示例输入来源](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/d175746d8b1dec6df2771ec699d4556c76f9d61e/examples/media) 为上游 aviator.jpg、fox.jpg。motion.mp4 是改名的 aviator.mp4，sound.wav 是从 fox.mp4 提取的双声道 WAV。混参预览为这些样例在本地生成的检查图。未使用私人素材。
- 权重清单 [tools/int4_r2v.json](../tools/int4_r2v.json) 固定了 6 个仓库版本，模型及各辅助组件分别遵循其来源条款。模型文件不随节点包分发。
- DMD2 v3 g0042 来自 [Alissonerdx 的 MAGI-2-ComfyUI](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/94bc118df750c7fa1dd62ad3c8f9d1aad10abf9f/loras)。按原文件键名和张量形状实现加载并保留原有缩放。另兼容 [LatentFlow 的部分投影命名](https://github.com/alisson-anjos/LatentFlow/blob/main/backend/latentflow/training/backends/magi2.py#L35-L38)。ZIP 不含 LoRA 原件或转换件。
- Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. 请遵守根目录的 [LICENSE](../LICENSE) 和 [NOTICE](../NOTICE)。
