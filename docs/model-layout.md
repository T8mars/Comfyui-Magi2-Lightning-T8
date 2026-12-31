[简体中文](model-layout.md) · [English](model-layout_EN.md) · [首页](../README.md)

# MAGI-2 模型目录与手动下载

从 `ComfyUI/models/` 开始。首次使用选一套扩散权重，再补齐共享组件。已经安装 2.25bpw 时，可以把 1.35bpw 放在旁边。

![MAGI-2 模型目录与手动下载](media/model-layout-zh.png)

## 1 · 选择扩散权重

| 版本 | 下载到 | 检查内容 |
|---|---|---|
| [FITQ 1.35bpw](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/fa76a47b76787df08007a27dd46b4c486b8e0b63/1.35bpw) | `magi2/MAGI-2-FITQ/1.35bpw/` | 99.17 GB，5 秒实测 |
| [FITQ 2.25bpw](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/0bf74d9f202de1e85c09ca74433ab25eeb98cfc3/2.25bpw) | `magi2/MAGI-2-FITQ/2.25bpw/` | 152.26 GB |
| [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot/tree/8896fed3ef8ee20b12bc317a4283e4247e6931da) | `magi2/MAGI-2-INT4-ConvRot/` | 244.85 GB，索引与 41 个分片 |

每个 FITQ 精度目录直接放 `config.json`、`magi2_fitq_manifest.json`、`core.safetensors` 和从 `moe_layer_02.safetensors` 到 `moe_layer_37.safetensors` 的全部 36 个专家分片。不要多套一层目录，也不要跨精度混用分片。

**音频统计文件**　手动下载时，将 [audio_latent_stats.safetensors](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot/blob/8896fed3ef8ee20b12bc317a4283e4247e6931da/audio_latent_stats.safetensors) 放在所选 FITQ 目录中，与 `core.safetensors` 同级。也可以放到 `magi2/MAGI-2-INT4-ConvRot/` 供两档共用。运行 FITQ 时，后者只需这个 672 字节的文件。

## 2 · 安装共享组件

推荐在节点根目录运行下面的命令。它会按清单下载约 22.74 GB。手动安装时，表中每个链接都指向指定版本的文件，保存时使用第一列的相对路径。

```shell
python tools/download_int4.py --components-only --models-dir ../../models/magi2
```

GGUF 需要分词器。保留完整的 `qwen35-vision/`，其中包含分词器、预处理配置和视觉权重。此套配置只使用 Qwen 视觉权重的最后一个分片。图片和视频参考还需要 `Wan2.2_VAE.pth`。

| 保存位置，相对 `ComfyUI/models/magi2/` | 来源 | 上游路径 |
|---|---|---|
| [`Qwen3.5-27B-Q4_K_M.gguf`](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/blob/3221f178a6b842d04f1fb42f1c413534adcc0a6a/Qwen3.5-27B-Q4_K_M.gguf) | unsloth/Qwen3.5-27B-GGUF | — |
| [`turbo_vae/.gitattributes`](https://huggingface.co/sand-ai/MAGI-2-TurboVAED/blob/e71461270f40d2d3f0105961213ba959e06d668b/.gitattributes) | sand-ai/MAGI-2-TurboVAED | `.gitattributes` |
| [`turbo_vae/LICENSE`](https://huggingface.co/sand-ai/MAGI-2-TurboVAED/blob/e71461270f40d2d3f0105961213ba959e06d668b/LICENSE) | sand-ai/MAGI-2-TurboVAED | `LICENSE` |
| [`turbo_vae/NOTICE`](https://huggingface.co/sand-ai/MAGI-2-TurboVAED/blob/e71461270f40d2d3f0105961213ba959e06d668b/NOTICE) | sand-ai/MAGI-2-TurboVAED | `NOTICE` |
| [`turbo_vae/README.md`](https://huggingface.co/sand-ai/MAGI-2-TurboVAED/blob/e71461270f40d2d3f0105961213ba959e06d668b/README.md) | sand-ai/MAGI-2-TurboVAED | `README.md` |
| [`turbo_vae/config.json`](https://huggingface.co/sand-ai/MAGI-2-TurboVAED/blob/e71461270f40d2d3f0105961213ba959e06d668b/config.json) | sand-ai/MAGI-2-TurboVAED | `config.json` |
| [`turbo_vae/model.safetensors`](https://huggingface.co/sand-ai/MAGI-2-TurboVAED/blob/e71461270f40d2d3f0105961213ba959e06d668b/model.safetensors) | sand-ai/MAGI-2-TurboVAED | `model.safetensors` |
| [`ear_vae.pyt`](https://huggingface.co/earlab/EAR_VAE/blob/5950873f1bca6d105fb873af8b68f43b05380093/pretrained_weight/ear_vae_44k.pyt) | earlab/EAR_VAE | `pretrained_weight/ear_vae_44k.pyt` |
| [`Wan2.2_VAE.pth`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/blob/921dbaf3f1674a56f47e83fb80a34bac8a8f203e/Wan2.2_VAE.pth) | Wan-AI/Wan2.2-TI2V-5B | — |
| [`qwen35-vision/chat_template.jinja`](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/chat_template.jinja) | Qwen/Qwen3.5-27B | `chat_template.jinja` |
| [`qwen35-vision/config.json`](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/config.json) | Qwen/Qwen3.5-27B | `config.json` |
| [`qwen35-vision/model.safetensors-00011-of-00011.safetensors`](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/model.safetensors-00011-of-00011.safetensors) | Qwen/Qwen3.5-27B | `model.safetensors-00011-of-00011.safetensors` |
| [`qwen35-vision/model.safetensors.index.json`](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/model.safetensors.index.json) | Qwen/Qwen3.5-27B | `model.safetensors.index.json` |
| [`qwen35-vision/preprocessor_config.json`](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/preprocessor_config.json) | Qwen/Qwen3.5-27B | `preprocessor_config.json` |
| [`qwen35-vision/tokenizer.json`](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/tokenizer.json) | Qwen/Qwen3.5-27B | `tokenizer.json` |
| [`qwen35-vision/tokenizer_config.json`](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/tokenizer_config.json) | Qwen/Qwen3.5-27B | `tokenizer_config.json` |
| [`qwen35-vision/video_preprocessor_config.json`](https://huggingface.co/Qwen/Qwen3.5-27B/blob/81a287ca484a5e71148f5beb7f367bb5286d70f9/video_preprocessor_config.json) | Qwen/Qwen3.5-27B | `video_preprocessor_config.json` |

## 3 · 可选 LoRA 与示例输入

**[103 号六步工作流](media/workflows/103.png)** 默认使用 [DMD2 v4 g0120 · 240.7 MB](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors)。将 `magi2_dmd2_v4_4-6step_WIP_g0120.safetensors` 放入 `ComfyUI/models/loras/`，刷新模型列表即可。[修订版 v3 g0042 · 113.3 MB](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) 可替换 v4，两版任选其一。[安装说明与校验值](dmd2.md)

使用其他 LoRA 时，打开 [86 号](media/workflows/86.png)，选择文件并设置非零强度。兼容的 LoRA 可串联。

86 号可以直接上传两张图片，或把 [sample_inputs](../sample_inputs/) 中的 `aviator.jpg` 和 `fox.jpg` 复制到 `ComfyUI/input/`。

**验证**　在节点目录运行以下命令。验证 2.25 时将参数改为 `--bpw 2.25`。若缺少组件，请重新运行对应的下载命令。

```shell
python tools/download_fitq.py --models-dir ../../models/magi2 --bpw 1.35 --verify-only
```

[LICENSE](../LICENSE) · [NOTICE](../NOTICE) · [INT4](../tools/int4_r2v.json) · [FITQ 1.35](../tools/fitq_135.json) · [FITQ 2.25](../tools/fitq_225.json)
