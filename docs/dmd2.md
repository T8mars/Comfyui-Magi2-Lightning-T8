[中文首页](../README.md) · [English](../README_EN.md) · [作者说明 / Author's notes](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/DISTILL_LORAS.md)

# MAGI-2 DMD2 · 可选加速 LoRA

**[103 号 · DMD2 v4 高速对打工作流 PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png)**　·　[JSON](../example_workflows/103_低显存极速版_FITQ_1.35bpw_高速对打_DMD2_v4_6步_5秒.json)　·　[下载配套的 v4 g0120](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors)

将 `magi2_dmd2_v4_4-6step_WIP_g0120.safetensors` 原文件放入 `ComfyUI/models/loras/`，刷新模型列表后导入 103。加载器已经接好。默认强度 1.0，6 步，848×480，20 帧/秒，5 秒，种子 42。若文件放在子目录，请在第二栏重新选择。运行报告应显示 216 个匹配目标，忽略 0 项。只有 103 号默认启用加速 LoRA。

[![103 号 · 完整连线](media/workflows/103.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png)

103 复用 v4 高速动作测试的设置。作者将 v4 标为实验版，常规用途推荐修订版 v3。切换到 v3 后应匹配 144 项。高速动作仍需检查重影和肢体连续性。

| 下载 / Download | 文件大小 / Bytes | 匹配投影 / Targets | SHA-256 |
|---|---:|---:|---|
| [v3 g0042 修订版 / Revised](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) | 113,280,072 | 144 | `585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091` |
| [v4 g0120 实验版 / Experimental](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors) | 240,699,960 | 216 | `e198caa3ecdb6d060848178d4d678e0f052827eafc632502df1edb4aa67b990c` |

## 下载与接线

为 103 下载权重时，在节点目录执行下方命令。把 `v4` 换成 `v3` 或 `both` 可选修订版或两份。加 `--verify-only` 可离线校验。

```shell
python tools/download_lora.py --version v4 --loras-dir ../../models/loras
```

**手动接入其他工作流**　103 号已接好，可跳过以下步骤。

1. 将原文件保存在 `ComfyUI/models/loras/`。重启 ComfyUI 或刷新模型列表。
2. 打开 [97](media/workflows/97.png) 或 [82](media/workflows/82.png)。将 [86](media/workflows/86.png) 里的 `T8MAGI2NativeLoRA` 插在加载器与采样器的 **MODEL** 连线上。保留 CLIP 原连线。需要叠加时串联其他适配器。两个 DMD2 版本单独试。
3. 选一份文件，强度设为 **1.0**，采样设为 **6 步**，保留 `full`。T8 原生采样器沿用 Euler，视频偏移 7、音频偏移 3。首次验证请在报告中核对投影数量和忽略项。文件名中的 4 步已不属于作者推荐设置。
4. 如需使用 ComfyUI 官方 **仅加载模型 LoRA** 节点，可先转换原文件，再选择生成的 `_comfy.safetensors`。转换时不会改动原文件。直接用 T8 加载原文件可省去转换。

```shell
python tools/convert_lora.py ../../models/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors
```

**同名旧文件**　作者沿用了 v3 文件名。经核对，新版保留的 288 个张量与旧文件逐项一致。T8 对完整 SHA-256 匹配的首发 g0042 原文件跳过第 0、1、38、39 层的 32 个张量。下载器会保留这份旧文件，另存 `_clean.safetensors`。已转换的旧版请从原文件重新转换，选择新的输出路径 `--out`，或直接下载修订版。其他 LoRA 不会按文件名过滤。

## v4 六步实测

FITQ 1.35bpw，Windows，RTX 5090 Laptop 24 GB，64 GB 内存。用 97 号的缓存与加速设置，加入 v4，强度 1.0，种子 42。双人高速对练，848×480、20 fps、100 帧、5 秒原声。整条工作流 479.35 秒，采样 439.73 秒，216 个投影匹配，忽略 0 项。连拳、闪避与腾空横踢可辨，腿脚有短暂拖糊，贴身格挡时手臂有粘连。这是单次成片检查，未做同场景速度或画质对照。

## English

In one six-step v4 sparring clip on Windows, FITQ 1.35bpw took 439.73 s to sample and 479.35 s end to end (RTX 5090 Laptop 24 GB, 64 GB RAM, 848×480, 100 frames at 20 fps, seed 42, strength 1.0). All 216 targets matched. Fast kicks showed brief motion smearing and the arms sometimes merged during blocks. This single run does not establish comparative speed or quality.

Workflow [103](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png) is prewired for v4 g0120. Put the original file in `ComfyUI/models/loras/`. Refresh the model list. In a subfolder, select the file manually. Expect 216 matched targets and zero ignored tensors. Use the steps below only to adapt other workflows.

Use one DMD2 file at a time. The author recommends revised v3 over experimental v4. Run the download command from the node directory. Replace `v4` with `v3` or `both` as needed. Add `--verify-only` to check files offline.

For manual setup, insert the `T8MAGI2NativeLoRA` node shown in 86 on the MODEL link in 97 or 82. Keep CLIP connected directly. For a six-step test use strength 1.0, Euler, video/audio shifts 7/3 and full evaluation. Inspect fast motion for ghosting or color changes. The original file works in the T8 node. For ComfyUI’s built-in model-only LoRA loader, convert it first using the second command.

Only the exact original g0042 SHA-256 triggers removal of the 32 edge tensors. Existing originals are preserved. The downloader uses a `_clean` suffix when the original occupies the same name. Reconvert old converted files from their raw original with a fresh `--out` path.
