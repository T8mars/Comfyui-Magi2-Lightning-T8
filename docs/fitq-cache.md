**简体中文**　/　[English](fitq-cache-en.md)

# MAGI-2 Lightning T8 · 自动专家缓存

从 v1.2.0 起，节点可以按实际可用内存为 FITQ 分配专家缓存。[返回首页](../README.md) · [工作流图库](workflow-images.md) · [原始计时](fitq-120.json)

## 先用 97 号

重启 ComfyUI，拖入 [97 号 PNG](media/workflows/97.png)，改提示词后运行。生成 10 秒用 [98 号](media/workflows/98.png)。两份模板均为 848 × 480、20 fps、8 个完整步骤、完整路由、Sage Fine、INT8 计算。要用 BF16，在计算精度节点把 dense 和 experts 都改为 bf16。

[全部推荐工作流](../example_workflows/) · [导出 API](workflow-images.md) · [Linux 与容器](linux.md) · [模型与下载位置](model-layout.md)

| 设置 | 用法 |
| --- | --- |
| 专家路由与读取策略 → ram_policy | 选择 `fitq_auto`，按层分片的 FITQ 模型，启用预取、完整路由和 `auto_nvme`。Windows 和 Linux 都自动选择并行直读，Linux 的模型盘不支持时改用普通读取。 |
| 显存与预取 → ram_cache_gb | `-1` 自动，正数限制主机权重缓存总量，单位 GiB，包括主干、缩放参数和专家编码。`0` 关闭主机缓存。 |
| 显存与预取 → vram_cache_gb | 模板设为 `0`，把显存留给计算。手动设置 `-1` 可尝试显存缓存，可能改变分块和输出。 |
| 查看路由与计时 | 查看实际缓存、常驻专家数、覆盖层数和内存回收记录。 |

## 不同内存的机器

- **32 GB** 可用自动档。可用量较低时优先缓存主干。希望限制到 4 GiB 时用 [82 号](media/workflows/82.png) 或 [83 号](media/workflows/83.png)。
- **64 GB** 先试 97 或 98。同时运行其他应用可以把自动档上限设成 16。实际进程还要容纳编码、解码、临时缓冲和框架，工作集可能明显高于缓存上限。
- **128 GB** 仍按实时可用量分配。关闭显存权重缓存时，全部 1.35 专家编码、缩放参数和 4 GiB 主干预算合计约 73.28 GiB。系统和运行时另需空间。已按实际模型头核对容量，未在 128 GB 实机测试。

自动档同时考虑可用内存和 系统限制（Windows 剩余提交额度，Linux 可见的容器内存上限），填充前会再检查一次，计划预留至少 12 GiB。预算低于 7 GiB 时优先缓存主干。步间可用量低于 8 GiB 时，尝试释放专家缓存，目标恢复到约 10 GiB 可用或释放全部可回收专家。无法保证抵御其他程序突然的大额分配。

内存命中仍需把权重传给显卡。速度同时受注意力计算、频率和读写重叠影响。常驻范围是一次采样的多步复用，默认不跨队列持有。

## 历史对照

下文保留测试时的编号。当前入口只提供 82、83、86、91、97、98、102 和 103。

92、93 号申请连续专家缓存，上限 24 GiB，94 号为 16 GiB。95 号按首次使用频率保留，可能造成大量分散读取，仅供实验。96 号优先缓存主干。旧工作流沿用原设置。

请遵守原项目与模型的许可证和非商业使用范围。

[![97 号 · 5 秒自动专家缓存](media/workflows/97.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png)

## 自动档省了多少读取

同一段倒茶对白，848×480、20 fps、5 秒、完整 8 步、种子 42，1.35bpw、INT8、Sage Fine、无 LoRA。显存权重缓存关闭，PyTorch 分配器上限 10.5 GiB。点击编号下载工作流，或[播放有声原片](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-int8.mp4)。

| ID | 缓存 / Cache GiB | 进程峰值 / Working set GiB | 8 steps (s) | Total (s) | 专家读取 / Staged GB | SSD GB |
|---|---:|---:|---:|---:|---:|---:|
| [82](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) | 4.00 | 9.34 | 592.06 | 634.38 | 580.33 | 712.64 |
| [97](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) | 22.37 | 27.70 | 561.56 | 600.82 | 442.88 | 574.37 |
| 92 | 22.37 | 27.69 | 532.16 | 568.99 | 442.88 | 575.27 |
| 96 | 22.50 | 25.41 | 533.01 | 570.82 | 555.58 | 596.27 |

97 号采样启动时可用 36.84 GiB，常驻 36 层的 35,049 份专家编码，共 15.84 GiB。相对 82 号，专家分批读取减少 **23.7%**，整盘读取减少 **19.4%**，总耗时减少 **5.3%**，进程内存峰值增加 18.36 GiB。四份样片的 100 帧 RGB24 像素和解码 PCM 音频逐项一致。文件封装和工作流元数据可能不同。

专家读取包含分片对齐开销，SSD 为整块设备的读数，含主干权重和其他活动，两者不可相加。92 与 97 的实际用量近似、专家读取相同，耗时仍相差约 32 秒。多次取样才能判断小幅速度差异。

## FP8、INT8 与原生投影

当前 91 号默认关闭显存权重缓存。下表的历史对照使用 16 GiB 主机缓存上限和自动显存缓存，适合显存充足的机器。请求 3 秒，实际 78 帧、25 fps、3.12 秒，32,070 tokens。首尾两步用 Sage，中间六步用 SOL。完整路由，8 步，种子 42，无 LoRA。三份工作流只改变稠密和专家投影精度以及保存路径，未设显存分配器限额。

| 工作流 / Workflow | 8 steps (s) | Total (s) | VRAM (GiB) | SSIM Y vs 76 | Video + audio |
|---|---:|---:|---:|---:|---|
| 76 · BF16 | 483.69 | 530.17 | 16.45 | 1.000 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-bf16.mp4) |
| 85 · FP8 | 403.30 | 441.13 | 16.29 | 0.947 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-fp8.mp4) |
| [91 · INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png) | 379.88 | 416.15 | 16.16 | 0.963 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-int8.mp4) |

85 号运行了 53,568 次 FP8 稠密投影和 188,080 次 FP8 专家投影，投影结果回到 BF16。FP8 与 INT8 的整段耗时分别减少 16.8% 和 21.5%。SSIM 只表示与本次 BF16 样片的逐帧亮度相似度，不能判断动作、口型或其他镜头的好坏。[算子支持与回退条件](fitq-precision.md)

两组均使用 RTX 5090 Laptop 24 GB、64 GB 内存、Windows、单 NVMe，每档各跑一次。显存是整卡峰值，含桌面占用。不同分组的帧数、缓存和注意力策略不同，不能把两组提速相乘。

## FITQ 1.35 同机对照 · WF 与 T8

我们用本地适配 FITQ 的 [WF-MAGI2 v4.1.0](https://github.com/Work-Fisher/WF-MAGI2/releases/tag/v4.1.0) 节点跑了同一条文戏，保留了 WF 的文本编码、路由、缓存和 BF16 分组计算。两边的提示词、种子 42、32,070 tokens、848×480、25 fps、8 个完整步骤和 Sage + SOL 安排相同。对照引擎时先看两行 BF16。FP8、INT8 行还改变了 T8 的投影精度。

| 配置 | 帧数 | 8 步 s | 整单 s | 相对 WF | 显存 GiB | 内存 GiB |
|---|---:|---:|---:|---:|---:|---:|
| WF · BF16 | 75 | 533.50 | 653.36 | 1.00× | 19.09 | 22.87 |
| 76 · BF16 | 78 | 483.69 | 530.17 | 1.23× | 16.45 | 20.20 |
| 85 · FP8 | 78 | 403.30 | 441.13 | 1.48× | 16.29 | 20.22 |
| [91](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png) · INT8 | 78 | 379.88 | 416.15 | 1.57× | 16.16 | 20.24 |

整单包含采样前处理、采样、解码和保存。单看 8 步采样速度，T8 BF16 是 WF 的 **1.10×**，T8 INT8 是 **1.40×**。WF 进入采样节点前用了 96.62 秒，T8 INT8 用了 24.94 秒。缓存预算和实际帧数也不同。两份 BF16 成片前 75 帧的平均亮度 SSIM 为 0.758，画面存在差异。

## 5 秒和 10 秒 · 换模型与换缓存

使用同一个倒茶场景提示词，848×480、20 fps、8 步、种子 42、完整路由、Sage Fine，无 LoRA。关闭显存权重缓存，在 24 GB 卡上把 PyTorch 分配器限制为 10.5 GiB。2.25 行在对应的 71 或 72 号中切换模型。各档在开发过程中分别跑一次。

| 片长 · 工作流 · 模型 | 8 步 s | 整单 s | 专家读取 GB | 显存 GiB | 内存 GiB |
|---|---:|---:|---:|---:|---:|
| 5 s · 71 · 2.25 BF16 | 687.30 | 725.31 | 991.78 | 6.47 | 9.35 |
| 5 s · 71 · 1.35 BF16 | 665.33 | 736.96 | 580.06 | 5.86 | 9.30 |
| 5 s · [82](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) · 1.35 INT8 | 592.06 | 634.38 | 580.33 | 6.02 | 9.34 |
| 5 s · [97](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) · 1.35 INT8 | 561.56 | 600.82 | 442.88 | 6.05 | 27.70 |
| 10 s · 72 · 2.25 BF16 | 1386.49 | 1438.60 | 996.11 | 10.77 | 9.35 |
| 10 s · 72 · 1.35 BF16 | 1430.39 | 1487.28 | 582.64 | 10.30 | 9.30 |
| 10 s · [83](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png) · 1.35 INT8 | 1207.55 | 1259.42 | 582.97 | 10.31 | 9.34 |
| 10 s · [98](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png) · 1.35 INT8 | 1263.04 | 1316.38 | 468.53 | 10.32 | 24.45 |

82 / 83 限制主机权重缓存为 4 GiB，97 / 98 根据采样时可用内存自动分配。两组缓存对照分别核对了解码后的全部 RGB 帧和音频采样，同片长内完全相同。改变投影精度会改变输出。1.35 的 BF16 和 INT8 平均亮度 SSIM 依次为 0.943 和 0.871。

10 秒片中，83 号的注意力区间含投影，用了 602.35 秒。83 和 98 号从主机分批传到显卡的数据量分别为 595.08 和 595.06 GB。后台读盘能与计算重叠，专家批次交接分别用了 13.37 和 14.03 秒，其中也包括调度与传输。内存命中可以省掉磁盘读取，仍需把权重送往显卡。

10 秒对照中，逐帧亮度 SSIM 最低的位置在约 9 秒。两边人物和构图相近，嘴形、右手握姿与壶把轮廓有可见区别。建议对有口型或复杂手部动作的镜头逐段复核。

专家读取是分批读取器提交的字节，包含对齐开销。显存为整卡峰值，内存为节点进程工作集峰值。5 秒 1.35 BF16 的采样前处理较慢，10 秒 2.25 BF16 最后两步与后台文件校验重叠。模型变小能减轻读取压力，整单耗时也受注意力计算、启动和读写重叠影响。

[逐步计时与校验结果](fitq-480p.json) · [返回首页](../README.md)
