[中文首页](../README.md) · [English](../README_EN.md) · [模型目录 / Model layout](model-layout.md)

# 八份中文工作流 / Eight recommended workflows

选择 **PNG**，保存原图后拖入 ComfyUI。GitHub 预览缩略图可能没有工作流数据。也可以用 **JSON**。设备数字是建议起点，12 GB 档为大显卡限额测试。旧的实验编号只在历史数据中保留。

Open **PNG** and save the original image to keep its embedded graph. Drag it or the JSON into ComfyUI. The figures are suggested starting points. The 12 GB profile used an allocator limit on a larger GPU. Other workflow IDs in old test tables refer to past measurements.

| Workflow | Suggested RAM · VRAM | Download |
|---|---|---|
| **97**　5 s · Adaptive cache | 64 GB · 12 GB | [JSON](../example_workflows/97_T8_FITQ_1.35_自动专家缓存_INT8_480P_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) |
| **82**　5 s · Lower RAM | 32 GB · 12 GB | [JSON](../example_workflows/82_T8_FITQ_1.35_INT8_480P_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) |
| **83**　10 s · Lower RAM | 32 GB · 16 GB | [JSON](../example_workflows/83_T8_FITQ_1.35_INT8_480P_10秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png) |
| **98**　10 s · Fewer reads | 64 GB · 16 GB | [JSON](../example_workflows/98_T8_FITQ_1.35_自动专家缓存_INT8_480P_10秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png) |
| **86**　Two images · KSampler · Optional LoRA | 32 GB · 16 GB | [JSON](../example_workflows/86_T8_FITQ_1.35_INT8_首尾BF16_KSampler_双图_LoRA_2秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/86.png) |
| **91**　3 s preview · Sage + SOL | 64 GB · 24 GB | [JSON](../example_workflows/91_T8_FITQ_1.35_INT8_Sage_SOL_480P_3秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png) |
| **102**　Action test · 256×144 · 8/16/25 steps | 32 GB · 16 GB | [JSON](../example_workflows/102_T8_FITQ_1.35_动作_同镜8-16-25步_256x144_自动缓存.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/102.png) |
| **103**　DMD2 v4 · Fast sparring · 6 steps · 5 s | 64 GB · 16 GB | [JSON](../example_workflows/103_T8_FITQ_1.35_DMD2_v4_高速对打_6步_480P_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png) |

86 号的示例图片在 [sample_inputs](../sample_inputs/)。把两张图放进 `ComfyUI/input/`。LoRA 默认关闭。

For workflow 86, copy the two sample images to `ComfyUI/input/`. LoRA starts disabled. [LoRA](dmd2.md) · [Linux](linux.md)

需要 API 格式时，在插件目录执行以下命令。 / To export API prompts, run this from the node directory.

```shell
python tools/make_workflows.py --api-dir ../../output/magi2-api
```

## 103　高速对打 · 6 步 / Fast sparring · DMD2 v4

这份工作流需要 [v4 g0120 原文件](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors)，保留原名放进 `ComfyUI/models/loras/`。已接好强度 1.0 的加速 LoRA。[设置与实测](dmd2.md)

Save the original v4 g0120 file under `ComfyUI/models/loras/`. This template has the LoRA enabled at strength 1.0. [Setup and results](dmd2.md)

[![103 · 6 步高速对打](media/workflows/103.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png)

## 97　5 秒 · 自动专家缓存 / 5 s · Adaptive cache

[![97 5 秒 · 自动专家缓存](media/workflows/97.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png)

## 82　5 秒 · 低内存 / 5 s · Lower RAM

[![82 5 秒 · 低内存](media/workflows/82.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png)

## 83　10 秒 · 低内存 / 10 s · Lower RAM

[![83 10 秒 · 低内存](media/workflows/83.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png)

## 98　10 秒 · 减少重复读取 / 10 s · Fewer reads

[![98 10 秒 · 减少重复读取](media/workflows/98.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png)

## 86　双图 · KSampler · 可选 LoRA / Two images · KSampler · Optional LoRA

[![86 双图 · KSampler · 可选 LoRA](media/workflows/86.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/86.png)

## 91　3 秒预览 · Sage + SOL / 3 s preview · Sage + SOL

[![91 3 秒预览 · Sage + SOL](media/workflows/91.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png)

## 102　动作对比 · 256×144 · 8/16/25 步 / Action test · 256×144 · 8/16/25 steps

[![102 动作对比 · 256×144 · 8/16/25 步](media/workflows/102.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/102.png)
