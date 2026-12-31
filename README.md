**简体中文**　/　[English](README_EN.md)

# MAGI-2 Lightning · T8

在 ComfyUI 中用文字、图片、视频和声音生成有声短片。支持多参考、叠加 LoRA、原生 KSampler 和 NVMe 分层读取。

> **仅限非商业用途。** MAGI 材料、衍生模型和输出受 [MAGI 许可全文](LICENSE) 约束，包括第 III 节的商业使用限制、第 V.2 节的训练限制及附件 1 的可接受使用政策。商业使用须事先取得单独书面授权。

**[下载 103 号六步加速 LoRA · DMD2 v4 g0120 · 240.7 MB](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors)**

保留原文件名，放入 `ComfyUI/models/loras/`。[安装说明与校验值](docs/dmd2.md)

**日常文戏**建议从 [97 号](docs/media/workflows/97.png) 开始，用 FITQ 1.35bpw、INT8、Sage Fine，完整跑 8 步，无需加速 LoRA。

[速度与画质优化](#速度与画质优化) · [整段实测](#6-整段速度实测) · [推荐工作流](#7-推荐方案与工作流) · [安装与权重](#安装与权重)

![竹院倒茶 · FITQ 2.25bpw · 8 步实测片段](docs/media/tea.gif)

竹院倒茶 · 纯文本生成 · 848×480 · 完整 8 步 · 无加速 LoRA

[有声原片](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-t8-sage-sol.mp4) · [5 秒](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-5s.mp4) · [10 秒](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-10s.mp4)

## 速度与画质优化

### 1. 推理引擎与 GPU 计算

T8 按层加载权重，用 Triton 在 GPU 上分块解码 FITQ。MoE 按路由结果分批处理专家和 token，把选行与激活量化融合到一个算子里，再将 SwiGLU 与旋转融合，减少中间数据搬运。

| 单算子测试 | 对照 | 实测加速 |
|---|---|---:|
| FITQ 1.35 稠密层投影 | BF16 → INT8 / FP8 | 2.96× / 1.87× |
| FITQ 1.35 专家投影 | BF16 → INT8 / FP8 | 2.08× / 1.59× |
| 专家选行与激活量化 | 常规 INT8 → 融合 INT8 | 1.21× |
| QK 归一化与 RoPE，4096 行 | PyTorch 3.927 ms → 融合算子 0.232 ms | 16.90× |

投影测试使用真实权重和随机激活，稠密权重提前转换。加速比按未取整的耗时计算。各项加速只适用于对应算子，不能相乘推算整段速度。

[INT8、FP8、专家融合和 QK + RoPE 实测](docs/fitq-precision.md) · [原始计时](docs/fitq-110.json)

### 2. 注意力机制

- **细节优先**用 `sage_fine`。长序列分块处理查询，每块都能访问全部键。
- **快速预览**用 91 号的 `sage_sol_fast`。8 步中首尾用 Sage，第 2–7 步用 SOL 筛选视频块。文本和音频保留完整注意力，运动细节可能变化。

### 3. 模型量化与低显存运行

支持 INT4 ConvRot 和分片版 FITQ。FITQ 2.25bpw 的模型目录约 152.26 GB，1.35bpw 约 **99.17 GB**，均不含共享组件。小显存设备可分批把当前需要的专家送入显卡。

同一段 5 秒文戏从 2.25 换成 1.35，BF16 分片读取量减少 **41.5%**，8 步采样仅省时 **3.2%**。两边仍要处理 41,693 个 token，读盘也与计算重叠。在 1.35 上改用 INT8，采样从 **665.3 秒降至 592.1 秒**，再省 **11.0%**。

<details>
<summary>展开 5 秒对照表，点击模型名播放原片</summary>

| FITQ · 5 秒 | 采样前 (秒) | 8 步采样 (秒) | 整段 (秒) | 显存 (GiB) | 读取量 (GB) |
|---|---:|---:|---:|---:|---:|
| [2.25 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-5s.mp4) | 24.1 | 687.3 | 725.3 | 6.465 | 991.8 |
| [1.35 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-bf16.mp4) | 57.6 | 665.3 | 737.0 | 5.858 | 580.1 |
| [1.35 · INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-int8.mp4) | 27.7 | 592.1 | 634.4 | 6.015 | 580.3 |

848×480，20 fps，Sage Fine，种子 42，4 GiB 主机缓存，RTX 5090 Laptop 24 GB，单次实测。1.35 原生组文本编码启动较慢，比较采样请看 8 步一栏。PyTorch 分配器限额 10.5 GiB。点击表内模型名试听原片。

</details>

### 4. 内存与磁盘读取

预取让下一层的读盘和传输与当前层的计算重叠。主机内存保留压缩后的专家权重，后续步骤只补读缺少的部分。缓存上限只约束权重，进程还需要工作内存。

**64 / 128 GB 内存**先试 [97 · 5 秒](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) 或 [98 · 10 秒](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png)。保持 `fitq_auto` 和 `ram_cache_gb = -1`，按采样时可用内存分配，内存紧张时尝试回收。**32 GB 或多任务**先试 [82](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) / [83](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png)，缓存上限 4 GiB。

**v1.3.2** 支持 Windows 和 Linux 并行复制大块专家数据。Windows 沿用异步直读。Linux 的 `auto_nvme` 并行读取主干、专家和 GGUF 文本编码器，优先用 `O_DIRECT`，不支持时回退到普通读取。容器内存预算计入可回收的干净文件缓存，扣除待写和正在写回的数据。

<details>
<summary>查看 Linux 与 Windows 的实测条件，以及缓存对 5 秒和 10 秒视频的影响</summary>

[PR #1](https://github.com/T8mars/Comfyui-Magi2-Lightning-T8/pull/1) 在 RTX 4090 D 48 GB、90 GiB 容器和 NFS 网络盘上各测一次，5 秒视频用时从 **720.3 秒降至 429.7 秒**，解码后的音画一致。该组内存和显存缓存均设为自动，97 号默认显存缓存为 `0`。[Linux 设置、免出片自检与测量条件](docs/linux.md)

[Windows 97 号复测](docs/changes.md)用时 **628.16 秒**，同机历史样片为 600.82 秒。100 帧和双声道音频解码后一致。复测可用内存更少，磁盘状态也不同，无法单独判断并行复制的提速幅度。下方的 5 秒缓存对照使用历史样片。

以下两组在 Windows 上用 FITQ 1.35bpw、INT8、848×480、20 fps 和完整 8 步测试。

- **5 秒，Sage Fine**　64 GB 实机从 82 切到 97，专家读取量从 580.3 降到 442.9 GB，整段从 634.4 降到 600.8 秒，进程内存峰值从 9.34 增至 27.70 GiB。解码后画面和音频一致。
- **10 秒，Sage Fine**　83 → 98，专家读取量 583.0 → 468.5 GB，整段 1259.4 → 1316.4 秒，进程内存峰值 9.34 → 24.45 GiB。200 帧和音频解码后一致。本次 83 号更快也更省内存，98 号减少读盘。

</details>

### 5. 画质保护与精度选择

97 号保留完整专家路由和 8 步采样。想保留首尾两步的 BF16 投影，可像 86 号一样设 `window = middle`。要做画质对照，把 `dense` 和 `experts` 都设为 `bf16`。Windows NVMe 的单镜长序列在完整路由下按专家顺序用 FP32 累加，减少数值波动。

**同一段文戏，只有投影精度不同。** FITQ 1.35bpw，848×480，25 fps，请求 3 秒，实际 78 帧。Sage + SOL，完整 8 步，种子 42，无 LoRA。点击精度查看有声原片。

| 投影精度 | 整段耗时 | 相对 BF16 节时 | 峰值显存 | 亮度 SSIM |
|---|---:|---:|---:|---:|
| [BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-bf16.mp4) | 530.17 s | — | 16.45 GiB | 1.000 |
| [FP8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-fp8.mp4) | 441.13 s | 16.8% | 16.29 GiB | 0.947 |
| [INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-int8.mp4) | **416.15 s** | **21.5%** | 16.16 GiB | 0.963 |

逐帧亮度 SSIM 衡量这段视频与 BF16 样片的相似程度，无法判断口型或动作是否自然。换场景时建议固定种子，重点检查脸、手和高速运动。

RTX 5090 Laptop 24 GB、64 GB 内存，各档实测一次。[设置和完整对照](docs/fitq-cache.md) · [逐步计时](docs/fitq-480p.json)

### 6. 整段速度实测

**相对原版最高测得 5.62×。** 对照 [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/d175746d8b1dec6df2771ec699d4556c76f9d61e) 的 INT4 小样，两次基线分别对应 **3.56×** 和 **5.62×**。后者遇到磁盘慢读，T8 使用双 SSD 优化。该倍数受存储影响，不能外推到 480p。

下表是独立的 **FITQ 2.25bpw** 测试。RTX 5090 Laptop 24 GB，64 GB 内存，单 NVMe，848×480，25 fps，目标 3 秒，8 步。WF 使用本地适配 FITQ 的 [WF-MAGI2 v4.1.0](https://github.com/Work-Fisher/WF-MAGI2/releases/tag/v4.1.0)。

| 注意力 | T8 整段 | WF 整段 | T8 加速 / 节时 | 峰值显存 T8 / WF |
|---|---:|---:|---:|---:|
| Sage Fine | **516.67 s** | 671.77 s | 1.30× / 23.1% | 16.82 / 18.19 GiB |
| Sage + SOL | **491.50 s** | 645.52 s | 1.31× / 23.9% | 16.78 / 18.15 GiB |

整段含编码、采样、解码和保存。两边潜空间长度相同，原生导出分别为 78 和 75 帧。每档各跑一次，缓存与实现有差异。[逐步耗时、内存和四段原片](docs/validation.md)

**FITQ 1.35bpw，Sage + SOL** 同机请求 3 秒。WF 的 BF16 用时 **653.36 秒**，T8 的 BF16 为 **530.17 秒（1.23×）**，T8 的 INT8 为 **416.15 秒（1.57×）**。比较引擎时先看 BF16，1.57× 还包含切换投影精度的收益。两边预处理、缓存预算和画面有差异。

**六步高速对打**使用 [103 号与实验版 DMD2 v4](docs/dmd2.md)，848×480、20 fps、5 秒，整段 **479.35 秒**。快速踢腿有短暂拖影，格挡时手臂偶有粘连。该镜头只跑了一次，无法用它推算相对 8 步文戏的加速比。

### 7. 推荐方案与工作流

- **日常文戏**选 97 号，64 GB 内存起步。32 GB 内存或多任务用 82 号。生成 10 秒视频时，速度优先选 83 号，减少读盘选 98 号。
- **高速动作**先用 102 号在 256×144 对比 8、16、25 步，选能保住动作细节的最低步数，建议上限 25 步。想试六步加速可用 103 号。
- **细节优先**可换 FITQ 2.25bpw、BF16 投影与 Sage Fine 做对照。双图或自选 LoRA 用 86 号，快速预览用 91 号。

下列八份模板均使用 FITQ 1.35bpw，保留原文件名。中文节点标题、设备建议和操作说明见画布。

[Linux 与云端设置](docs/linux.md) · [修订版 DMD2 v3 与实验版 v4](docs/dmd2.md) · [可导入的工作流图册](docs/workflow-images.md)

[![97 号 · ComfyUI 自动专家缓存工作流](docs/media/workflows/97.png)](docs/media/workflows/97.png)

| 用途 | 建议内存 · 显存 | 可导入文件 |
|---|---|---|
| **97**　5 秒 · 自动专家缓存 | 64 GB · 12 GB | [JSON](example_workflows/97_T8_FITQ_1.35_自动专家缓存_INT8_480P_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) |
| **82**　5 秒 · 低内存 | 32 GB · 12 GB | [JSON](example_workflows/82_T8_FITQ_1.35_INT8_480P_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) |
| **83**　10 秒 · 低内存 | 32 GB · 16 GB | [JSON](example_workflows/83_T8_FITQ_1.35_INT8_480P_10秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png) |
| **98**　10 秒 · 减少重复读取 | 64 GB · 16 GB | [JSON](example_workflows/98_T8_FITQ_1.35_自动专家缓存_INT8_480P_10秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png) |
| **86**　双图 · KSampler · 可选 LoRA | 32 GB · 16 GB | [JSON](example_workflows/86_T8_FITQ_1.35_INT8_首尾BF16_KSampler_双图_LoRA_2秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/86.png) |
| **91**　3 秒预览 · Sage + SOL | 64 GB · 24 GB | [JSON](example_workflows/91_T8_FITQ_1.35_INT8_Sage_SOL_480P_3秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png) |
| **102**　动作对比 · 256×144 · 8/16/25 步 | 32 GB · 16 GB | [JSON](example_workflows/102_T8_FITQ_1.35_动作_同镜8-16-25步_256x144_自动缓存.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/102.png) |
| **103**　DMD2 v4 · 高速对打 · 6 步 · 5 秒 | 64 GB · 16 GB | [JSON](example_workflows/103_T8_FITQ_1.35_DMD2_v4_高速对打_6步_480P_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png) |

重启 ComfyUI 后打开示例模板，或把 JSON、PNG 原图拖入画布。建议开启预取，读取方式选 `auto_nvme`。表中硬件为起步建议，12 GB 档在 24 GB 显卡上限制分配器模拟，128 GB 内存仅核验容量规划。除单列的 Linux 数据外，整段实测均来自 Windows。

**86** 可选自己的两张图，也可把 [sample_inputs](sample_inputs/) 里的 `aviator.jpg` 和 `fox.jpg` 复制到 `ComfyUI/input/`。LoRA 强度默认 0。 **102** 默认生成三段低分辨率对照。**103** 默认 6 步，其他六份模板默认完整 8 步。

#### 直接生成 16 fps 或在解码后插帧

- **原生 16 fps**　把采样器或 KSampler 准备节点的「帧率」填为 `16`，保留解码节点到「创建视频」的 `fps` 连线。5 秒输出 80 帧，10 秒输出 160 帧，音频按输出时长同步裁剪。无需插帧模型。可用帧率为 12.5、16、20、25，其中 16 和 20 为实验选项。
- **已有 12.5 fps 画面**　解码后接 **T8 MAGI-2 · 插帧到指定帧率**，原帧率设为 `12.5`，目标设为 `16`。将插帧节点输出的画面和 `fps` 接入「创建视频」，音频沿用原轨。RIFE 或 FILM 权重放在 `ComfyUI/models/frame_interpolation/`，用 ComfyUI 自带的 Load Frame Interpolation Model 加载。

#### 六步工作流与加速 LoRA 下载

**103 · 高速对打**　[下载可导入的 PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png) · [工作流 JSON](example_workflows/103_T8_FITQ_1.35_DMD2_v4_高速对打_6步_480P_5秒.json) · [下载配套的 v4 g0120](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors)

原版 103 号只需下载 **v4**。刷新模型列表后打开工作流，默认强度 1.0，6 步，848×480，20 帧/秒，5 秒。其余 7 份工作流无需下载 DMD2。

[修订版 v3 g0042 · 113.3 MB](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) 可选。如需试用，在 LoRA 加载器中用它替换 v4。两版任选其一。

## 安装与权重

建议使用支持 BF16 的 NVIDIA 显卡和本地 NVMe。Windows 实测环境为 Python 3.12、PyTorch 2.13 CUDA 13.0。沿用 ComfyUI 的 PyTorch 2.8+ 和匹配的 torchvision。加速工作流需要匹配的 Triton，Windows 实测使用 `triton-windows` 3.7.1.post27。

在 [ComfyUI Manager](https://registry.comfy.org/nodes/magi2-lightning-t8) 搜索 `magi2-lightning-t8`，认准发布者 `t8star`。手动安装可在 ComfyUI 根目录使用同一 Python 环境运行以下命令。

```shell
git clone https://github.com/T8mars/Comfyui-Magi2-Lightning-T8.git custom_nodes/Comfyui-Magi2-Lightning-T8
python -m pip install -r custom_nodes/Comfyui-Magi2-Lightning-T8/requirements.txt
```

进入节点目录。第一行下载共享组件，约 22.74 GB。第二行下载 [FITQ 1.35 分片](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/main/1.35bpw)，约 99.17 GB。需要 2.25 时把第二行改为 `--bpw 2.25`，约 152.26 GB。两档任选其一，均可断点续传。

```shell
python tools/download_int4.py --components-only --models-dir ../../models/magi2
python tools/download_fitq.py --bpw 1.35 --models-dir ../../models/magi2
```

分片位于 `ComfyUI/models/magi2/MAGI-2-FITQ/` 下的 `2.25bpw` 或 `1.35bpw`。本节点按层读取，单体文件无法直接替代分片。已有 [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) 可使用 68 / 69 号工作流。

只启用一份 T8 MAGI-2 节点，避免同名冲突。

<details>
<summary>可选加速 · 在 Windows 本地编译 CPU 解包与文件读取模块</summary>

这两项只附源码。安装 MSVC 和 Windows SDK 后，在 x64 Native Tools 命令行中进入节点目录，使用 ComfyUI 的 Python。CPU 解包模块需要 AVX2 和 F16C。

```bat
python tools/build_native.py
python tools/build_win_io.py
```

重启后会自动探测 CPU 解包模块。Windows 读取模块还需要在启动 ComfyUI 的同一个 CMD 窗口执行 `set MAGI2_T8_NATIVE_IO=1`，默认关闭。可以分别试用，在相同工作流下比较。

</details>

## 模型目录结构图

**扩散模型任选一档。** 两档 FITQ 可以并存，分别保留完整分片。音频统计文件可共用。LoRA 放在 `models/loras/`。

![ComfyUI 模型放置结构，包含 FITQ、INT4、GGUF、视觉组件、VAE 和 LoRA](docs/media/model-layout-zh.png)

**[查看每个文件的下载地址、保存位置和校验方法](docs/model-layout.md)**

## 来源与许可

T8 基于 [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) 独立修改。感谢 [IHaBiS](https://huggingface.co/IHaBiS/MAGI-2-FITQ)、[FITQ](https://github.com/Morrowmake/fitq)、[WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2) 和 [LightX2V](https://light-ai.top/LightX2V-BLOG/posts/MAGI-2-Inference-Optimization/) 的工作。

[LICENSE](LICENSE) · [NOTICE](NOTICE) · [改动清单](docs/changes.md) · [第三方许可](THIRD_PARTY_LICENSES.md)

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

## T8

[B站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线 AI 应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)

API 与在线应用链接含推广参数，安装和本地运行均无需注册。
