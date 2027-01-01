[中文首页](../README.md) · [English](../README_EN.md) · [模型目录 / Model layout](model-layout.md)

# 工作流图册 · 18 份 / Workflow gallery

只需下载一份 JSON 或 PNG 原图，拖入 ComfyUI 画布即可。第一张表按场景对照 FITQ 低显存极速版和均衡版，第二张表为 INT4 质量版。硬件建议仅针对 1.35，12 GB 档通过大显卡限额测试。

Drag a JSON or the full-resolution PNG into ComfyUI. Compare the two FITQ presets by scene in the first table. The last column gives 1.35bpw starting points. The second table lists INT4 Quality presets for dialogue (112) and fast action (113). The 12 GB profile was tested with an allocator cap.

| 场景 | 1.35bpw · 低显存极速版 | 2.25bpw · 均衡版 8 步 | 1.35 内存 / 显存 (GB) |
|---|---|---|---|
| 5 秒文戏 · 自动缓存 | **97** [JSON](../example_workflows/97_低显存极速版_FITQ_1.35bpw_文戏_自动缓存_8步_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) | **108** [JSON](../example_workflows/108_均衡版_FITQ_2.25bpw_文戏_自动缓存_8步_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/108.png) | 64 / 12 |
| 5 秒文戏 · 省内存 | **82** [JSON](../example_workflows/82_低显存极速版_FITQ_1.35bpw_文戏_省内存_8步_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) | **104** [JSON](../example_workflows/104_均衡版_FITQ_2.25bpw_文戏_省内存_8步_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/104.png) | 32 / 12 |
| 10 秒长镜头 · 省内存 | **83** [JSON](../example_workflows/83_低显存极速版_FITQ_1.35bpw_长镜头_省内存_8步_10秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png) | **105** [JSON](../example_workflows/105_均衡版_FITQ_2.25bpw_长镜头_省内存_8步_10秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/105.png) | 32 / 16 |
| 10 秒长镜头 · 自动缓存 | **98** [JSON](../example_workflows/98_低显存极速版_FITQ_1.35bpw_长镜头_自动缓存_8步_10秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png) | **109** [JSON](../example_workflows/109_均衡版_FITQ_2.25bpw_长镜头_自动缓存_8步_10秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/109.png) | 64 / 16 |
| 2 秒双图 · KSampler · 可选 LoRA | **86** [JSON](../example_workflows/86_低显存极速版_FITQ_1.35bpw_双图_KSampler_可选LoRA_8步_2秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/86.png) | **106** [JSON](../example_workflows/106_均衡版_FITQ_2.25bpw_双图_KSampler_可选LoRA_8步_2秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/106.png) | 32 / 16 |
| 3 秒预览 · Sage + SOL | **91** [JSON](../example_workflows/91_低显存极速版_FITQ_1.35bpw_快速预览_Sage_SOL_8步_3秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png) | **107** [JSON](../example_workflows/107_均衡版_FITQ_2.25bpw_快速预览_Sage_SOL_8步_3秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/107.png) | 64 / 24 |
| 动作分镜 · 每段 2 秒 | **102** [JSON](../example_workflows/102_低显存极速版_FITQ_1.35bpw_动作对照_8-16-25步_2秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/102.png) | **110** [JSON](../example_workflows/110_均衡版_FITQ_2.25bpw_动作分镜_8步_2秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/110.png) | 32 / 16 |
| 5 秒高速对打 | **103** [JSON](../example_workflows/103_低显存极速版_FITQ_1.35bpw_高速对打_DMD2_v4_6步_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png) | **111** [JSON](../example_workflows/111_均衡版_FITQ_2.25bpw_高速对打_8步_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/111.png) | 64 / 16 |

| INT4 ConvRot · 质量版 | 采样步数 | 分辨率与时长 | 下载 |
|---|---:|---|---|
| 文戏 | 10 步 | 848×480 · 5 秒 | **112** [JSON](../example_workflows/112_质量版_INT4_文戏_10步_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/112.png) |
| 武戏 | 16 步 | 848×480 · 5 秒 | **113** [JSON](../example_workflows/113_质量版_INT4_武戏_16步_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/113.png) |

86 和 106 号的双图示例位于 [sample_inputs](../sample_inputs/)，LoRA 默认关闭。只有 103 号需要 [DMD2 v4](dmd2.md)。

Use the [sample images](../sample_inputs/) for 86 and 106 or choose your own. Only 103 needs [DMD2 v4](dmd2.md). Both INT4 workflows run without LoRA. [Linux](linux.md)

导出 API 工作流 / Export ComfyUI API prompts

```shell
python tools/make_workflows.py --api-dir ../../output/magi2-api
```

## 低显存极速版 · FITQ 1.35bpw / Low VRAM & speed

### 97　5 秒文戏 · 自动缓存 / 5 s dialogue · Adaptive cache · 8 步

[![97 5 秒文戏 · 自动缓存](media/workflows/97.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png)

### 82　5 秒文戏 · 省内存 / 5 s dialogue · Lower RAM · 8 步

[![82 5 秒文戏 · 省内存](media/workflows/82.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png)

### 83　10 秒长镜头 · 省内存 / 10 s shot · Lower RAM · 8 步

[![83 10 秒长镜头 · 省内存](media/workflows/83.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png)

### 98　10 秒长镜头 · 自动缓存 / 10 s shot · Adaptive cache · 8 步

[![98 10 秒长镜头 · 自动缓存](media/workflows/98.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png)

### 86　2 秒双图 · KSampler · 可选 LoRA / 2 s two-image · KSampler · Optional LoRA · 8 步

[![86 2 秒双图 · KSampler · 可选 LoRA](media/workflows/86.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/86.png)

### 91　3 秒预览 · Sage + SOL / 3 s preview · Sage + SOL · 8 步

[![91 3 秒预览 · Sage + SOL](media/workflows/91.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png)

### 102　同镜动作对照 / Same-action comparison · 8/16/25 步

[![102 同镜动作对照](media/workflows/102.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/102.png)

### 103　5 秒高速对打 / 5 s sparring · 6 · DMD2 v4 步

[![103 5 秒高速对打](media/workflows/103.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png)

## 均衡版 · FITQ 2.25bpw / Balanced

### 108　5 秒文戏 · 自动缓存 / 5 s dialogue · Adaptive cache · 8 步

[![108 5 秒文戏 · 自动缓存](media/workflows/108.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/108.png)

### 104　5 秒文戏 · 省内存 / 5 s dialogue · Lower RAM · 8 步

[![104 5 秒文戏 · 省内存](media/workflows/104.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/104.png)

### 105　10 秒长镜头 · 省内存 / 10 s shot · Lower RAM · 8 步

[![105 10 秒长镜头 · 省内存](media/workflows/105.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/105.png)

### 109　10 秒长镜头 · 自动缓存 / 10 s shot · Adaptive cache · 8 步

[![109 10 秒长镜头 · 自动缓存](media/workflows/109.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/109.png)

### 106　2 秒双图 · KSampler · 可选 LoRA / 2 s two-image · KSampler · Optional LoRA · 8 步

[![106 2 秒双图 · KSampler · 可选 LoRA](media/workflows/106.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/106.png)

### 107　3 秒预览 · Sage + SOL / 3 s preview · Sage + SOL · 8 步

[![107 3 秒预览 · Sage + SOL](media/workflows/107.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/107.png)

### 110　三段动作分镜 / Three action shots · 8 步

[![110 三段动作分镜](media/workflows/110.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/110.png)

### 111　5 秒高速对打 / 5 s sparring · 8 步

[![111 5 秒高速对打](media/workflows/111.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/111.png)

## 质量版 · INT4 ConvRot / Quality

### 112　文戏 · 5 秒 / Dialogue · 5 s · 10 步

[![112 文戏 · 5 秒](media/workflows/112.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/112.png)

### 113　武戏 · 5 秒 / Fast action · 5 s · 16 步

[![113 武戏 · 5 秒](media/workflows/113.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/113.png)
