[简体中文](model-layout.md) · [English](model-layout_EN.md) · [Home](../README_EN.md)

# MAGI-2 file locations and manual downloads

Start at `ComfyUI/models/`. Choose one diffusion model and install the shared components. You can keep 1.35bpw and 2.25bpw side by side.

![MAGI-2 file locations and manual downloads](media/model-layout-en.png)

## 1 · Choose the diffusion weights

| Model | Destination | Check |
|---|---|---|
| [FITQ 1.35bpw](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/fa76a47b76787df08007a27dd46b4c486b8e0b63/1.35bpw) | `magi2/MAGI-2-FITQ/1.35bpw/` | 99.17 GB, 5 s tested |
| [FITQ 2.25bpw](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/0bf74d9f202de1e85c09ca74433ab25eeb98cfc3/2.25bpw) | `magi2/MAGI-2-FITQ/2.25bpw/` | 152.26 GB |
| [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot/tree/8896fed3ef8ee20b12bc317a4283e4247e6931da) | `magi2/MAGI-2-INT4-ConvRot/` | 244.85 GB, index and 41 shards |

Each FITQ directory directly contains `config.json`, `magi2_fitq_manifest.json`, `core.safetensors` and all 36 files from `moe_layer_02.safetensors` through `moe_layer_37.safetensors`. Avoid nested duplicate folders and mixing variants.

**Audio statistics**　Place [audio_latent_stats.safetensors](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot/blob/8896fed3ef8ee20b12bc317a4283e4247e6931da/audio_latent_stats.safetensors) beside `core.safetensors` in the selected FITQ directory, or put it under `magi2/MAGI-2-INT4-ConvRot/` to share it across both variants. FITQ only needs this 672-byte file from the INT4 repository.

## 2 · Install the shared components

Run the command below from the node directory to download approximately 22.74 GB. For manual setup, follow the pinned links and save files at the relative paths in the first column.

```shell
python tools/download_int4.py --components-only --models-dir ../../models/magi2
```

GGUF requires a tokenizer. Keep the listed tokenizer, processor files and vision weights together under `qwen35-vision/`. This setup uses only the final Qwen weight shard for vision. Image and video references also require `Wan2.2_VAE.pth`.

| Save under `ComfyUI/models/magi2/` | Source | Upstream path |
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

## 3 · Optional LoRAs and sample inputs

**[Workflow 103](media/workflows/103.png)** uses [DMD2 v4 g0120 · 240.7 MB](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors) for six-step generation. Save `magi2_dmd2_v4_4-6step_WIP_g0120.safetensors` in `ComfyUI/models/loras/`, then refresh the model list. [Revised v3 g0042 · 113.3 MB](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) can replace v4. Use one DMD2 file at a time. [Setup and checksums](dmd2.md)

For other LoRAs, open [86](media/workflows/86.png), choose a file and set a nonzero strength. Chain loaders to combine compatible adapters.

Choose two images in 86 or copy `aviator.jpg` and `fox.jpg` from [sample_inputs](../sample_inputs/) to `ComfyUI/input/`.

**Verification**　Run the following from the node directory. Substitute `--bpw 2.25` for the larger model. If required files are missing, rerun the corresponding downloader.

```shell
python tools/download_fitq.py --models-dir ../../models/magi2 --bpw 1.35 --verify-only
```

[LICENSE](../LICENSE) · [NOTICE](../NOTICE) · [INT4](../tools/int4_r2v.json) · [FITQ 1.35](../tools/fitq_135.json) · [FITQ 2.25](../tools/fitq_225.json)
