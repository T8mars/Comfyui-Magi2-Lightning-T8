[中文首页](../README.md) · [English](../README_EN.md) · [工作流 / Workflows](workflow-images.md)

# Linux · FITQ 自动专家缓存

**从 v1.3.0 起，Linux 也可以把部分 FITQ 专家编码留在主机内存里，后续采样步骤只读取缺少的部分。** 这项功能使用 64 位 Linux 的 `pread`，无需安装 Windows 读取模块。完整视频推理仍需 NVIDIA CUDA、支持 BF16 的显卡和匹配的 PyTorch。使用加速投影或注意力时需要相应内核。

## 在云端启用

1. 更新节点，重启 ComfyUI 后刷新网页。确认加载的 T8 只有一份。选择分片版 FITQ 1.35bpw 或 2.25bpw。
2. 打开 [97](media/workflows/97.png) 或 [98](media/workflows/98.png)。勾选预取，读取方式 `auto_nvme`，专家路由 `full`，内存策略 `fitq_auto`，内存缓存 `-1`。显存缓存 `0` 代表显存留给计算。旧工作流用的 `windows_nvme` 可在 Linux 上自动走 `pread`。
3. 看第一步后的终端日志和采样报告。出现 **Linux pread** 说明已选择读取方式。**专家已常驻** 后面的容量、层数和命中量才说明缓存已经建立和复用。一次采样结束后默认释放。
4. 若提示预算不足，检查云实例**分配给当前容器的内存**、其他任务和手动上限。固定 4 GiB 的 82/83 主要缓存主干。混合专家模型、关闭预取或独立打包目录不适用。检查是否手动设置了 `MAGI2_T8_HOT_ROWS=0` 或 `MAGI2_T8_GATHER=0`。

## 免出片自检

在节点目录使用 ComfyUI 环境的 Python。自检只读一个分片中两组专家编码的前 8 行，在 CPU 上校验两轮返回的字节。无需申请 GPU，也不会加载完整模型。

```shell
python tools/check_fitq_linux.py ../../models/magi2/MAGI-2-FITQ/1.35bpw
```

也可传入 `moe_layer_02.safetensors` 的完整路径。`identical` 应为 `true`，`pread_bytes` 的第二个数字应为 0，`hit_bytes` 应等于第一轮请求字节数。`available_gib` 是当前可用内存估计，`cgroup_headroom_gib` 为空表示未检测到可见的有限额度。这个小测试确认读取路径可用，生成时的实际缓存还取决于预算和路由。

## 内存与验证范围

按主机可用内存与可见的 [cgroup](https://docs.kernel.org/admin-guide/cgroup-v2.html) 余量取小值。支持 v1 和 v2，包括可见的上级限制、`memory.high` 与 `memory.max`。隐藏的宿主限制无法从容器内推断。自动预算在分配前预留至少 12 GiB，预算小于 7 GiB 时优先主干。步间可用量低于 8 GiB 时，尝试释放专家，直至可用量恢复至约 10 GiB 或可回收专家耗尽。主机权重缓存上限不等于整个进程的内存上限。

在 Linux 6.12 的 CPU 虚拟机中，使用真实分片的第 2 层、第 0 个头、32 行进行对照。完整命中时，两次读取返回的字节完全一致。

| 模型 | 首轮请求 | 第二轮缓存 12/32 行 | 第二轮缓存 32/32 行 |
|---|---:|---:|---:|
| FITQ 1.35bpw | 15 MiB | 9.375 MiB | 0 |
| FITQ 2.25bpw | 28 MiB | 17.5 MiB | 0 |

表中只统计该样本的专家编码读取请求。系统页缓存可能减少物理读盘，命中后仍需传输到显卡。Linux 的 CUDA 推理速度需在实际显卡、存储和容器上另测。

## English

With v1.3.0 or newer, open 97 or 98 on 64-bit Linux with an NVIDIA CUDA GPU. Select a sharded FITQ model, `auto_nvme`, prefetch, `full` routing, `fitq_auto` and a host cache of `-1`. Older `windows_nvme` selections map to POSIX reads on Linux. Windows extensions are unnecessary. Check the first step for resident expert bytes, layers and subsequent hits. Reading with `pread` alone does not guarantee residency.

The command above tests eight rows on CPU without sampling. Expect `identical: true` and a second read count of zero. The planner uses available host RAM and visible cgroup v1/v2 limits. It leaves 12 GiB free at admission, prioritizes core weights below a 7 GiB budget and attempts to release rows below 8 GiB of free RAM. The table covers expert code requests for 32 real rows in a Linux CPU VM. It excludes physical disk traffic, host-to-GPU transfers and end-to-end GPU timing.
