[简体中文](fitq-cache.md)　/　**English**

# Adaptive expert cache for FITQ

Extract one copy of the node package in ComfyUI/custom_nodes. Keep any previous copy outside the custom node folder. Follow the [installation and model guide](../README_EN.md), then restart ComfyUI. Model files are separate.

Drag the [5 second workflow](media/workflows/97.png) or [10 second workflow](media/workflows/98.png) onto the canvas. See [the JSON files](../example_workflows/), [API export](workflow-images.md) and [Linux setup](linux.md). Both workflows run 848 × 480 at 20 fps with eight full steps, Sage Fine, full expert routing and optional INT8 projections. Set dense and experts to bf16 to use the original projection precision.

- Select fitq_auto for layer-sharded FITQ with full routing, prefetch and `auto_nvme` (queued direct reads on Windows and Linux). Leave ram_cache_gb at -1. A positive value caps all host weight caches in GiB. Zero disables host weight caching.
- The templates leave vram_cache_gb at 0. GPU memory is still required for inference. An automatic GPU cache can change batch and chunk sizes.
- The planner checks current RAM and Windows commit headroom or visible Linux cgroup limits. Core weights take priority below a 7 GiB cache budget. Above that, contiguous experts can remain in memory across steps. The cache may release expert rows between steps if available memory falls below 8 GiB. The process needs memory in addition to the weight cache.
- At zero GPU weight cache the 1.35bpw experts need 66.75 GiB for codes and about 2.53 GiB for scales. Allow another 4 GiB for the core and additional room for the system. Capacity was checked against real shard headers. A 128 GB machine has not been benchmarked.
- Benchmark IDs are historical. Only 82, 83, 86, 91, 97, 98, 102 and 103 are packaged. Workflow 92 uses a 24 GiB host limit for five seconds, 93 does the same for ten seconds and 94 requests 16 GiB. Workflow 95 selects frequently routed rows and can fragment reads. Workflow 96 prioritizes the shared core. The default and existing workflows retain their original choices.

Read the execution report for actual residency and cache hits. Host hits still require transfers to the GPU. Less disk activity need not produce a proportional runtime gain.

The original [license](../LICENSE) and non-commercial restrictions apply.

[![Workflow 97 · Adaptive expert cache](media/workflows/97.png)](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png)

## Measured cache trade-offs

The five-second test uses 1.35bpw, 848×480, 20 fps, INT8 projections, Sage Fine, eight full steps, seed 42 and no LoRA. The GPU weight cache is off. PyTorch allocations are capped at 10.5 GiB. Select a workflow number to download its PNG or [play the result with sound](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-int8.mp4).

| ID | 缓存 / Cache GiB | 进程峰值 / Working set GiB | 8 steps (s) | Total (s) | 专家读取 / Staged GB | SSD GB |
|---|---:|---:|---:|---:|---:|---:|
| [82](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) | 4.00 | 9.34 | 592.06 | 634.38 | 580.33 | 712.64 |
| [97](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) | 22.37 | 27.70 | 561.56 | 600.82 | 442.88 | 574.37 |
| 92 | 22.37 | 27.69 | 532.16 | 568.99 | 442.88 | 575.27 |
| 96 | 22.50 | 25.41 | 533.01 | 570.82 | 555.58 | 596.27 |

Workflow 97 started with 36.84 GiB available. It kept 35,049 encoded experts across 36 layers in 15.84 GiB. Against 82, staged reads fell **23.7%**, total SSD reads fell **19.4%** and elapsed time fell **5.3%**. Peak process working set rose by 18.36 GiB. All four clips had identical decoded RGB24 frames and PCM audio. Container metadata may differ.

Staged reads include alignment. SSD reads include the core and unrelated drive activity. Do not sum the counters. Workflows 92 and 97 read the same number of staged bytes yet finished about 32 seconds apart. Timings vary between runs.

## FP8 and INT8 projections

Workflow 91 now disables GPU weight caching. This earlier test used a 16 GiB host cache and automatic GPU cache, with no allocator cap. A three-second request produced 78 frames at 25 fps (3.12 s), 32,070 tokens. Sage ran at the endpoints and SOL on the six inner steps, with full routing, seed 42 and no LoRA. Only projection settings and the output prefix changed.

| 工作流 / Workflow | 8 steps (s) | Total (s) | VRAM (GiB) | SSIM Y vs 76 | Video + audio |
|---|---:|---:|---:|---:|---|
| 76 · BF16 | 483.69 | 530.17 | 16.45 | 1.000 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-bf16.mp4) |
| 85 · FP8 | 403.30 | 441.13 | 16.29 | 0.947 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-fp8.mp4) |
| [91 · INT8](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png) | 379.88 | 416.15 | 16.16 | 0.963 | [MP4](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/tea-135-sol-int8.mp4) |

Workflow 85 ran 53,568 FP8 dense and 188,080 FP8 expert projections with BF16 outputs. FP8 reduced total time by 16.8% and INT8 by 21.5%. SSIM describes framewise luma similarity to this BF16 clip. It cannot rate lip sync, motion or other scenes. [Supported kernels and fallbacks](fitq-precision.md)

Both tests used a 24 GB RTX 5090 Laptop, 64 GB RAM, Windows and a single NVMe drive. One run per setting. GPU figures are board peaks including desktop use. Frame counts, cache budgets and attention settings differ between tests. Their speed ratios cannot be multiplied. [Per-step measurements](fitq-120.json) · [Workflow gallery](workflow-images.md)

## FITQ 1.35 on the same machine · WF and T8

We ran a local FITQ port of [WF-MAGI2 v4.1.0](https://github.com/Work-Fisher/WF-MAGI2/releases/tag/v4.1.0) using its text encoder, routing, cache and grouped BF16 path. Both nodes used the same prompt, seed 42, 32,070 tokens, 848×480, 25 fps, eight full steps and Sage + SOL schedule. Compare the two BF16 rows first. The FP8 and INT8 rows also change the projection precision.

| Setting | Frames | 8 steps (s) | Total (s) | vs WF | GPU GiB | RAM GiB |
|---|---:|---:|---:|---:|---:|---:|
| WF · BF16 | 75 | 533.50 | 653.36 | 1.00× | 19.09 | 22.87 |
| 76 · BF16 | 78 | 483.69 | 530.17 | 1.23× | 16.45 | 20.20 |
| 85 · FP8 | 78 | 403.30 | 441.13 | 1.48× | 16.29 | 20.22 |
| [91](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/91.png) · INT8 | 78 | 379.88 | 416.15 | 1.57× | 16.16 | 20.24 |

Total time includes preparation, sampling, decoding and saving. Across the eight steps alone, T8 BF16 achieved **1.10×** WF speed and T8 INT8 **1.40×**. WF took 96.62 s before its sampler node started, compared with 24.94 s for T8 INT8. Cache budgets and frame counts also differed. Mean luma SSIM over the first 75 frames of the BF16 videos was 0.758. The images differ.

## 5 and 10 seconds · Weights and cache settings

The same tea scene, 848×480, 20 fps, eight steps, seed 42, full routing, Sage Fine, no LoRA. GPU weight caching was disabled. The PyTorch allocator was capped at 10.5 GiB on the 24 GB card. For 2.25, we switched weights in 71 or 72. We ran each setting once during development.

| Clip · Workflow · Model | 8 steps (s) | Total (s) | Expert GB | GPU GiB | RAM GiB |
|---|---:|---:|---:|---:|---:|
| 5 s · 71 · 2.25 BF16 | 687.30 | 725.31 | 991.78 | 6.47 | 9.35 |
| 5 s · 71 · 1.35 BF16 | 665.33 | 736.96 | 580.06 | 5.86 | 9.30 |
| 5 s · [82](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/82.png) · 1.35 INT8 | 592.06 | 634.38 | 580.33 | 6.02 | 9.34 |
| 5 s · [97](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/97.png) · 1.35 INT8 | 561.56 | 600.82 | 442.88 | 6.05 | 27.70 |
| 10 s · 72 · 2.25 BF16 | 1386.49 | 1438.60 | 996.11 | 10.77 | 9.35 |
| 10 s · 72 · 1.35 BF16 | 1430.39 | 1487.28 | 582.64 | 10.30 | 9.30 |
| 10 s · [83](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/83.png) · 1.35 INT8 | 1207.55 | 1259.42 | 582.97 | 10.31 | 9.34 |
| 10 s · [98](https://raw.githubusercontent.com/T8mars/Comfyui-Magi2-Lightning-T8/main/docs/media/workflows/98.png) · 1.35 INT8 | 1263.04 | 1316.38 | 468.53 | 10.32 | 24.45 |

82 / 83 limit host weight caching to 4 GiB. 97 / 98 size the cache from available memory. Every decoded RGB frame and audio sample matched across cache policies at each duration. Precision changes did alter the output. Mean luma SSIM for 1.35 BF16 vs INT8 was 0.943 and 0.871 in duration order.

For the ten-second clip, attention including projections took 602.35 s in 83. Staged host-to-GPU traffic was 595.08 GB in 83 and 595.06 GB in 98. Background reads can overlap computation. Expert handoffs took 13.37 and 14.03 s respectively, including scheduling and transfers. Weights served from RAM still need to reach the GPU.

In the ten-second pair, framewise luma SSIM reached its minimum around 9 s. The subject and framing stayed similar, with visible differences in the mouth, grip and teapot handle. Check shots with dialogue or intricate hand motion individually.

Expert reads include alignment in the staged reader. GPU memory is peak board use. RAM is the peak process working set. Setup took longer for 5 s 1.35 BF16. The last two 10 s 2.25 BF16 steps coincided with background file verification. Smaller weights reduce read volume. Attention costs, startup and overlap between I/O and computation affect total time.

[Per-step data and output checks](fitq-480p.json) · [Home](../README_EN.md)
