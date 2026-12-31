[简体中文](README.md)　/　**English**

# MAGI-2 Lightning · T8

Generate video with synchronized audio in ComfyUI from text, images, video and sound. Combine references, stack LoRAs, use native KSampler and stream weights from NVMe.

> **Non-commercial use only.** The [MAGI license](LICENSE) applies to the materials, derivatives and outputs, including the commercial restrictions in Section III, training restrictions in Section V.2 and the Acceptable Use Policy in Annex 1. Commercial use requires separate prior written authorization.

**[Download the six-step LoRA for workflow 103 · DMD2 v4 g0120 · 240.7 MB](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors)**

Keep the original filename and save it in `ComfyUI/models/loras/`. [Setup and checksums](docs/dmd2.md)

**For dialogue**, start with [workflow 97](docs/media/workflows/97.png). It uses FITQ 1.35bpw, INT8 and Sage Fine for eight full steps without an acceleration LoRA.

[Speed and quality](#speed-and-quality) · [End-to-end results](#6-end-to-end-benchmarks) · [Workflows](#7-recommended-workflows) · [Installation and weights](#installation-and-weights)

![Pouring tea in a bamboo courtyard · FITQ 2.25bpw · 8 steps](docs/media/tea.gif)

Tea in a bamboo courtyard · Text only · 848×480 · 8 full steps · No acceleration LoRA

[With audio](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-t8-sage-sol.mp4) · [5 seconds](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-5s.mp4) · [10 seconds](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-10s.mp4)

## Speed and quality

### 1. Inference engine and GPU kernels

T8 loads weights layer by layer and decodes FITQ tiles on the GPU with Triton. The MoE path batches experts and tokens by routing choice. Fusing row selection with activation quantization and SwiGLU with rotation reduces intermediate transfers.

| Kernel benchmark | Comparison | Speedup |
|---|---|---:|
| FITQ 1.35 dense projections | BF16 → INT8 / FP8 | 2.96× / 1.87× |
| FITQ 1.35 expert projections | BF16 → INT8 / FP8 | 2.08× / 1.59× |
| Expert gather and activation quantization | Standard INT8 → fused INT8 | 1.21× |
| QK normalization and RoPE, 4,096 rows | PyTorch 3.927 ms → fused kernel 0.232 ms | 16.90× |

Projection tests used real weights and random activations, with dense weights converted in advance. Ratios use unrounded timings and apply to individual operations. Multiplying them would overstate end-to-end speed.

[INT8, FP8, expert fusion and QK + RoPE tests](docs/fitq-precision.md) · [Raw timings](docs/fitq-110.json)

### 2. Attention

- **For detail**, choose `sage_fine`. It splits long queries into chunks while keeping every key available to each chunk.
- **For previews**, try `sage_sol_fast` in workflow 91. Sage handles the first and last of eight steps. SOL selects video blocks in steps 2–7 and preserves full attention for text and audio. Motion detail can change.

### 3. Quantization and lower VRAM use

T8 supports INT4 ConvRot and sharded FITQ. The 2.25bpw and 1.35bpw directories take about 152.26 GB and **99.17 GB** respectively, excluding shared components. With limited VRAM, T8 can transfer active experts to the GPU in batches.

On the same five-second dialogue clip, switching from 2.25 to 1.35 at BF16 reduced staged reads by **41.5%** and eight-step sampling time by **3.2%**. Both runs still processed 41,693 tokens, and reads overlapped computation. Switching 1.35 to INT8 cut sampling time a further **11.0%**, from **665.3 s to 592.1 s**.

<details>
<summary>Five-second comparison and original clips</summary>

| FITQ · 5 s | Before sampling (s) | 8 steps (s) | Total (s) | VRAM (GiB) | Reads (GB) |
|---|---:|---:|---:|---:|---:|
| [2.25 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-5s.mp4) | 24.1 | 687.3 | 725.3 | 6.465 | 991.8 |
| [1.35 · BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-bf16.mp4) | 57.6 | 665.3 | 737.0 | 5.858 | 580.1 |
| [1.35 · INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-int8.mp4) | 27.7 | 592.1 | 634.4 | 6.015 | 580.3 |

848×480, 20 fps, Sage Fine, seed 42, 4 GiB host cache, single RTX 5090 Laptop 24 GB, one run per setting. A slower text startup affected 1.35 BF16. Compare the eight steps to isolate sampling. The 10.5 GiB allocator cap simulates a smaller budget. Click a model name for its output.

</details>

### 4. RAM and disk access

Prefetch overlaps reads and transfers for the next layer with work on the current layer. Keeping compressed expert weights in host RAM lets later steps fetch just the missing data. The cache limit covers weights only. The process also needs working memory.

**64 / 128 GB of RAM**　Start with [97 · 5 s](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) or [98 · 10 s](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png). Leave `fitq_auto` and `ram_cache_gb = -1` enabled. The node checks available memory at sampling time and can release cached experts under pressure. **32 GB or shared machines**　Use [82](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) / [83](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png) for a 4 GiB weight cache limit.

**v1.3.2** copies large expert blocks in parallel on Windows and Linux. Windows keeps asynchronous direct reads. On Linux, `auto_nvme` reads core weights, experts and the GGUF text encoder in parallel, preferring `O_DIRECT` and falling back to buffered reads. Container budgets count reclaimable clean file cache and exclude dirty pages and writeback.

<details>
<summary>Linux and Windows results, plus five- and ten-second cache comparisons</summary>

[PR #1](https://github.com/T8mars/Comfyui-Magi2-Lightning-T8/pull/1) reports **720.3 s to 429.7 s** for a five-second clip on a 48 GB RTX 4090 D with a 90 GiB container limit and NFS storage. Both caches were automatic. Workflow 97 defaults to `0` for the VRAM cache. Decoded frames and audio matched across the two runs. [Linux setup, CPU check and benchmark conditions](docs/linux.md#english)

[Workflow 97 on Windows](docs/changes.md) took **628.16 s**, compared with 600.82 s in an earlier run on the same laptop. All 100 decoded frames and stereo audio matched. Less RAM was available and disk conditions differed, so this test cannot isolate the effect of parallel copying. The five-second cache comparison below uses the earlier run.

Both cache comparisons used Windows, FITQ 1.35bpw, INT8, 848×480, 20 fps and eight full steps.

- **5 s, Sage Fine**　On a 64 GB system, moving from 82 to 97 cut staged reads from 580.3 to 442.9 GB and total time from 634.4 to 600.8 s. Peak working set rose from 9.34 to 27.70 GiB. Decoded frames and audio matched exactly.
- **10 s, Sage Fine**　83 → 98, staged expert reads 583.0 → 468.5 GB, total 1259.4 → 1316.4 s, peak working set 9.34 → 24.45 GiB. All 200 decoded frames and audio matched. In this run 83 was faster and used less RAM. Choose 98 to reduce disk reads.

</details>

### 5. Preserving detail and choosing precision

Workflow 97 keeps full expert routing and all eight sampling steps. Set `window = middle` as in 86 for BF16 projections on the first and last steps. Set both `dense` and `experts` to `bf16` for a reference run. With full routing on Windows NVMe, long single-shot sequences accumulate expert outputs in order in FP32 to reduce numerical variation.

**The same dialogue scene with three projection settings.** FITQ 1.35bpw, 848×480, 25 fps, three seconds requested, 78 frames produced. Sage + SOL, eight full steps, seed 42 and no LoRA. Select a precision to play the clip with audio.

| Projections | Total | Time saved vs BF16 | Peak VRAM | Luma SSIM |
|---|---:|---:|---:|---:|
| [BF16](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-bf16.mp4) | 530.17 s | — | 16.45 GiB | 1.000 |
| [FP8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-fp8.mp4) | 441.13 s | 16.8% | 16.29 GiB | 0.947 |
| [INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-int8.mp4) | **416.15 s** | **21.5%** | 16.16 GiB | 0.963 |

Frame-by-frame luma SSIM measures similarity to this BF16 clip. It cannot judge lip sync or natural movement. For a new scene, keep the seed fixed and check faces, hands and fast motion.

RTX 5090 Laptop 24 GB, 64 GB RAM. One run per setting. [Settings and comparisons](docs/fitq-cache-en.md) · [Per-step data](docs/fitq-480p.json)

### 6. End-to-end benchmarks

**Up to 5.62× vs the original wrapper** in a short INT4 test. Two runs of [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/d175746d8b1dec6df2771ec699d4556c76f9d61e) gave **3.56×** and **5.62×** speedups for T8. The larger ratio reflects a disk slowdown in the baseline. T8 used dual SSDs. These ratios do not predict 480p performance.

A separate **FITQ 2.25bpw** test used an RTX 5090 Laptop 24 GB, 64 GB RAM and one NVMe drive at 848×480, 25 fps, 3 seconds requested, 8 steps. WF ran a local FITQ port of [WF-MAGI2 v4.1.0](https://github.com/Work-Fisher/WF-MAGI2/releases/tag/v4.1.0).

| Attention | T8 total | WF total | Speedup / time saved | Peak VRAM T8 / WF |
|---|---:|---:|---:|---:|
| Sage Fine | **516.67 s** | 671.77 s | 1.30× / 23.1% | 16.82 / 18.19 GiB |
| Sage + SOL | **491.50 s** | 645.52 s | 1.31× / 23.9% | 16.78 / 18.15 GiB |

Totals include encoding, sampling, decoding and saving. Both processed the same latent lengths and exported 78 and 75 frames respectively. One run per setup, with different cache strategies. [Step timings, memory and all four clips](docs/validation.md)

**FITQ 1.35bpw with Sage + SOL** on the same laptop, three seconds requested. WF took **653.36 s** at BF16. T8 took **530.17 s (1.23×)** at BF16 and **416.15 s (1.57×)** at INT8. Use the BF16 pair to compare engines. The 1.57× result also includes a precision change. Preprocessing, cache budgets and output frames differed.

**Six-step sparring clip** with [workflow 103 and experimental DMD2 v4](docs/dmd2.md#english) took **479.35 s** for five seconds at 848×480 and 20 fps. Fast kicks showed brief smearing and arms occasionally merged during blocks. This single action clip cannot establish a speedup over an eight-step dialogue scene.

### 7. Recommended workflows

- **Dialogue** on 64 GB of RAM works well with 97. Use 82 with 32 GB or other applications open. For ten seconds, pick 83 for speed or 98 for fewer reads.
- **Fast action** is easier to compare with 102 at 256×144. Try 8, 16 and 25 steps, then use the lowest count that keeps the motion clear. We recommend staying at or below 25 steps. Try 103 for six-step acceleration.
- **For fine detail**, compare FITQ 2.25bpw, BF16 projections and Sage Fine. Pick 86 for two references or a custom LoRA, and 91 for previews.

All eight templates use FITQ 1.35bpw and retain their original filenames. Node titles, hardware guidance and instructions on the canvas are in Chinese.

[Linux and container setup](docs/linux.md) · [Revised DMD2 v3 and experimental v4](docs/dmd2.md) · [Importable workflow gallery](docs/workflow-images.md)

[![Workflow 97 in ComfyUI](docs/media/workflows/97.png)](docs/media/workflows/97.png)

| Workflow | Suggested RAM · VRAM | Download |
|---|---|---|
| **97**　5 s · Adaptive cache | 64 GB · 12 GB | [JSON](example_workflows/97_T8_FITQ_1.35_自动专家缓存_INT8_480P_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) |
| **82**　5 s · Lower RAM | 32 GB · 12 GB | [JSON](example_workflows/82_T8_FITQ_1.35_INT8_480P_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) |
| **83**　10 s · Lower RAM | 32 GB · 16 GB | [JSON](example_workflows/83_T8_FITQ_1.35_INT8_480P_10秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png) |
| **98**　10 s · Fewer reads | 64 GB · 16 GB | [JSON](example_workflows/98_T8_FITQ_1.35_自动专家缓存_INT8_480P_10秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png) |
| **86**　Two images · KSampler · Optional LoRA | 32 GB · 16 GB | [JSON](example_workflows/86_T8_FITQ_1.35_INT8_首尾BF16_KSampler_双图_LoRA_2秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/86.png) |
| **91**　3 s preview · Sage + SOL | 64 GB · 24 GB | [JSON](example_workflows/91_T8_FITQ_1.35_INT8_Sage_SOL_480P_3秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png) |
| **102**　Action test · 256×144 · 8/16/25 steps | 32 GB · 16 GB | [JSON](example_workflows/102_T8_FITQ_1.35_动作_同镜8-16-25步_256x144_自动缓存.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/102.png) |
| **103**　DMD2 v4 · Fast sparring · 6 steps · 5 s | 64 GB · 16 GB | [JSON](example_workflows/103_T8_FITQ_1.35_DMD2_v4_高速对打_6步_480P_5秒.json) · [PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png) |

Restart ComfyUI and open a template or drag the original JSON or PNG onto the canvas. Keep prefetch enabled and select `auto_nvme`. Hardware figures are starting points. The 12 GB profile used an allocator cap on a 24 GB GPU. Only capacity planning was checked for 128 GB RAM. All end-to-end tests ran on Windows except the separate Linux result.

For **86**, copy `aviator.jpg` and `fox.jpg` from [sample_inputs](sample_inputs/) to `ComfyUI/input/` or choose your own images. LoRA strength starts at zero. **102** produces three low-resolution clips by default. **103** uses six steps and the remaining six templates use eight full steps.

#### Native 16 fps and optional interpolation

- **Generate at 16 fps** by setting `fps` to `16` in the sampler or KSampler preparation node. Keep the decoder's `fps` output connected to Create Video. Five seconds gives 80 frames and ten seconds gives 160, with audio trimmed to match. No interpolation model is needed. The available rates are 12.5, 16, 20 and 25 fps. The 16 and 20 fps modes are experimental.
- **For existing 12.5 fps footage**, add **T8 MAGI-2 · 插帧到指定帧率** (`T8InterpolateToFPS`) after decoding. Set the source to `12.5` and the target to `16`. Connect its images and `fps` to Create Video and keep the original audio. Put RIFE or FILM weights in `ComfyUI/models/frame_interpolation/` and use ComfyUI's Load Frame Interpolation Model node.

#### Six-step workflow and LoRA downloads

**103 · Fast sparring**　[Download the workflow PNG](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/103.png) · [JSON](example_workflows/103_T8_FITQ_1.35_DMD2_v4_高速对打_6步_480P_5秒.json) · [Download v4 g0120](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v4_4-6step_WIP_g0120.safetensors)

For workflow 103, download **v4 only**. Refresh the model list and open 103. It uses strength 1.0 and six steps for five seconds at 848×480 and 20 fps. The other seven workflows run without DMD2.

[Revised v3 g0042 · 113.3 MB](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/bfa42368ea1f95ad3432900b1d54d5f15e555e54/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) is optional. Select it in the LoRA loader to replace v4. Use one DMD2 adapter at a time.

## Installation and weights

Use a BF16-capable NVIDIA GPU and local NVMe. Tested on Windows with Python 3.12 and PyTorch 2.13 for CUDA 13.0. Keep ComfyUI’s PyTorch 2.8+ and matching torchvision. The accelerated examples require a compatible Triton build. We tested `triton-windows` 3.7.1.post27.

Search [ComfyUI Manager](https://registry.comfy.org/nodes/magi2-lightning-t8) for `magi2-lightning-t8` by `t8star`. To install manually, run the following from the ComfyUI directory using its Python environment.

```shell
git clone https://github.com/T8mars/Comfyui-Magi2-Lightning-T8.git custom_nodes/Comfyui-Magi2-Lightning-T8
python -m pip install -r custom_nodes/Comfyui-Magi2-Lightning-T8/requirements.txt
```

Run these commands in the node directory. The first downloads shared components (22.74 GB). The second fetches [FITQ 1.35 shards](https://huggingface.co/IHaBiS/MAGI-2-FITQ/tree/main/1.35bpw) (99.17 GB). To use 2.25 instead, change the second command to `--bpw 2.25` (152.26 GB). Both downloads support resuming.

```shell
python tools/download_int4.py --components-only --models-dir ../../models/magi2
python tools/download_fitq.py --bpw 1.35 --models-dir ../../models/magi2
```

Place the `2.25bpw` or `1.35bpw` directory under `ComfyUI/models/magi2/MAGI-2-FITQ/`. The streaming loader expects layer shards. Single-file checkpoints require a different layout. Existing [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) users can start with workflows 68 / 69.

Enable only one copy of the T8 MAGI-2 nodes to prevent duplicate IDs.

<details>
<summary>Optional Windows builds for CPU unpacking and file reads</summary>

Both extensions ship as source. From an x64 Native Tools prompt with MSVC and the Windows SDK, enter the node directory and use ComfyUI’s Python. CPU unpacking requires AVX2 and F16C.

```bat
python tools/build_native.py
python tools/build_win_io.py
```

ComfyUI detects the CPU unpacker on restart. The Windows I/O worker is off by default. To try it, run `set MAGI2_T8_NATIVE_IO=1` in the same CMD window before starting ComfyUI. Compare each option separately with the same workflow.

</details>

## Model folder layout

**Pick one diffusion model.** Both FITQ variants can coexist in separate folders and share the audio statistics file. LoRAs go under `models/loras/`.

![ComfyUI file tree for FITQ, INT4, GGUF, vision, VAEs and LoRAs](docs/media/model-layout-en.png)

**[File-by-file download links, destinations and verification](docs/model-layout_EN.md)**

## Credits and license

An independent T8 modification of [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper). Thanks to [IHaBiS](https://huggingface.co/IHaBiS/MAGI-2-FITQ), [FITQ](https://github.com/Morrowmake/fitq), [WF-MAGI2](https://github.com/Work-Fisher/WF-MAGI2) and [LightX2V](https://light-ai.top/LightX2V-BLOG/posts/MAGI-2-Inference-Optimization/).

[LICENSE](LICENSE) · [NOTICE](NOTICE) · [Changes](docs/changes.md) · [Third-party licenses](THIRD_PARTY_LICENSES.md)

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

## T8

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [Free gallery](https://www.openzhenzhen.com) · [Online AI apps](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI bundle](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)

The API and online app links contain referral parameters. Local installation and inference require neither service.
