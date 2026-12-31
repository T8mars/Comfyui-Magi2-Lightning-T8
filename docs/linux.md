[中文首页](../README.md) · [English](../README_EN.md) · [工作流 / Workflows](workflow-images.md)

# Linux · FITQ 自动专家缓存

**从 v1.3.0 起，Linux 也可以把部分 FITQ 专家编码留在主机内存里，后续采样步骤只读取缺少的部分。** 从 v1.3.2 起，主干、专家和文本编码器优先使用 `O_DIRECT` 并行读取，与 Windows 的异步直读共用同一套暂存和缓存。并行直读使用 64 位 Linux 和 Python 标准库，无需安装 Windows 读取模块。完整视频推理仍需 NVIDIA CUDA、支持 BF16 的显卡和匹配的 PyTorch。使用加速投影或注意力时需要相应内核。

## 在云端启用

1. 更新节点，重启 ComfyUI 后刷新网页。确认加载的 T8 只有一份。选择分片版 FITQ 1.35bpw 或 2.25bpw。
2. 打开 [97](media/workflows/97.png) 或 [98](media/workflows/98.png)。勾选预取，读取方式 `auto_nvme`，专家路由 `full`，内存策略 `fitq_auto`，内存缓存 `-1`。显存缓存 `0` 代表显存留给计算。旧工作流用的 `windows_nvme` 在 Linux 上效果相同。`linux_pread` 经系统页缓存读取专家，保留用于对照。
3. 看第一步后的终端日志和采样报告。出现 `linux_direct` 表示优先并行直读，若磁盘拒绝直读，后续会有回退提示。`linux_pread` 表示专家读取经过系统页缓存。**专家已常驻** 后面的容量、层数和命中量才说明缓存已经建立和复用。一次采样结束后默认释放。
4. 若提示预算不足，检查云实例**分配给当前容器的内存**、其他任务和手动上限。固定 4 GiB 的 82/83 主要缓存主干。混合专家模型、关闭预取或独立打包目录不适用。检查是否手动设置了 `MAGI2_T8_HOT_ROWS=0` 或 `MAGI2_T8_GATHER=0`。

## 可选环境变量

| 变量 | 默认 | 用途 |
|---|---|---|
| `MAGI2_T8_POSIX_DIRECT` | `1` | 设为 `0` 时 `auto_nvme` 改走 `linux_pread`，便于同机对照。 |
| `MAGI2_T8_POSIX_QUEUE` | `16` | 同时等待的读取请求数，1 到 64。本地 NVMe 和网络盘都可以先用默认值。 |

模型盘不支持 `O_DIRECT` 时（例如部分 FUSE 挂载），日志会提示一次，随后自动改用普通并行读取，不影响出片。

## 免出片自检

在节点目录使用 ComfyUI 环境的 Python。自检只读一个分片中两组专家编码的前 8 行，在 CPU 上校验两轮缓存，并检查自动读取的字节。无需申请 GPU，也不会加载完整模型。

```shell
python tools/check_fitq_linux.py ../../models/magi2/MAGI-2-FITQ/1.35bpw
```

也可传入 `moe_layer_02.safetensors` 的完整路径。`identical` 应为 `true`，`pread_bytes` 的第二个数字应为 0，`hit_bytes` 应等于第一轮请求字节数。`available_gib` 是当前可用内存估计，`cgroup_headroom_gib` 为空表示未检测到可见的有限额度。生成时的实际缓存还取决于预算和路由。

自检中 `backend` 表示缓存对照使用的读取方式。`auto_nvme` 单独报告同一模型盘上的读取检查。

| 结果 | 含义 |
|---|---|
| `linux_direct` | 文件系统接受了直读标志，返回的数据与参考字节一致。 |
| `linux_buffered` | 直读不可用，缓冲读取校验通过。 |
| `linux_pread` | 系统不提供直读接口，或已设置环境变量关闭直读。 |
| `unaligned_eof` | 对齐读取会越过文件尾，此项未完成。 |

直读标志获接受不保证底层存储一定绕开了所有缓存。

## 内存与验证范围

按主机可用内存与可见的 [cgroup](https://docs.kernel.org/admin-guide/cgroup-v2.html) 余量取小值。支持 v1 和 v2，包括可见的上级限制、`memory.high` 与 `memory.max`。干净的文件缓存随时可以回收，活跃和不活跃两部分都计入余量，再扣除[等待写盘和正在写回的页面](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory-interface-files)。部分云平台把 `psutil` 的总量改成容器额度，并把文件缓存算作已用，此时主机一侧改读 `/proc/meminfo`。隐藏的宿主限制无法从容器内推断。自动预算在分配前预留至少 12 GiB，预算小于 7 GiB 时优先主干。步间可用量低于 8 GiB 时，尝试释放专家，直至可用量恢复至约 10 GiB 或可回收专家耗尽。主机权重缓存上限不等于整个进程的内存上限。

在 Linux 6.12 的 CPU 虚拟机中，使用真实分片的第 2 层、第 0 个头、32 行进行对照。完整命中时，两次读取返回的字节完全一致。下表用 `linux_pread` 统计专家编码。

| 模型 | 首轮请求 | 第二轮缓存 12/32 行 | 第二轮缓存 32/32 行 |
|---|---:|---:|---:|
| FITQ 1.35bpw | 15 MiB | 9.375 MiB | 0 |
| FITQ 2.25bpw | 28 MiB | 17.5 MiB | 0 |

表中只统计该样本的专家编码读取请求。系统页缓存可能减少物理读盘，命中后仍需传输到显卡。

同一批 32 行改用并行直读路径，另计对齐和缩放数据。1.35bpw 首轮请求 16,334,848 字节，2.25bpw 首轮请求 29,966,336 字节。第二轮两者都还请求了 598,016 字节，专家编码分别命中 15 和 28 MiB。两轮的编码和缩放数据均与原分片一致。该项检查使用 CPU 暂存和内存文件系统，不衡量磁盘速度或 GPU 速度。

## Linux 整条工作流实测

数据由 [PR #1](https://github.com/T8mars/Comfyui-Magi2-Lightning-T8/pull/1) 提供。与仓库 97 号默认值相比，这组测试将显存缓存从 0 调为 -1。

RTX 4090 D 48 GB，容器内存上限 90 GiB，模型放在 NFS 网络盘。FITQ 1.35bpw，848 × 480，20 fps，5 秒，8 步，种子 42，INT8，`sage_fine`，`fitq_auto`，内存和显存缓存都是 -1。每次运行前清掉模型文件的页缓存，每档各跑一次。

| 读取方式 | 编码提示词 | 第 1 步 | 第 2 到 8 步 | 整条工作流 |
|---|---:|---:|---:|---:|
| v1.3.1 `linux_pread` | 57.3 s | 205.5 s | 43 到 91 s | 720.3 s |
| 并行直读 | 12.2 s | 135.6 s | 37.5 到 38.8 s | 429.7 s |

两份成片解码后的画面和声音 MD5 相同。直读时 36 层专家共 66.7 GiB 全部留在内存里，后续步骤可以复用这部分专家权重。内存更小时只能留下一部分，后续步骤仍要读盘。首步主要取决于模型盘的速度，本地 NVMe、30 系和 50 系显卡没有测过。

## English

With v1.3.2 or newer, open 97 or 98 on 64-bit Linux with an NVIDIA CUDA GPU. Select a sharded FITQ model, `auto_nvme`, prefetch, `full` routing, `fitq_auto` and a host cache of `-1`. It uses parallel `O_DIRECT` reads for the core, the experts and the text encoder, and falls back to buffered reads if the volume rejects the flag. Older `windows_nvme` selections behave the same on Linux. Select `linux_pread` or set `MAGI2_T8_POSIX_DIRECT=0` to read experts through the page cache for comparison. `MAGI2_T8_POSIX_QUEUE` (default 16) sets the number of outstanding requests. Windows extensions are unnecessary. Check the first step for resident expert bytes, layers and subsequent hits. The reading method alone does not guarantee residency.

The command above tests eight rows on CPU without sampling. Expect `identical: true` and a second read count of zero. The extra `auto_nvme` result identifies whether the direct flag was accepted (`linux_direct`), buffered I/O took over (`linux_buffered`), direct I/O is disabled (`linux_pread`) or alignment prevented the test (`unaligned_eof`). The planner uses available host RAM and visible cgroup v1/v2 limits. The planner counts both file lists and deducts dirty pages and pages under writeback. It leaves 12 GiB free at admission, prioritizes core weights below a 7 GiB budget and attempts to release rows below 8 GiB of free RAM. The table covers expert code requests for 32 real rows in a Linux CPU VM. It excludes physical disk traffic, host-to-GPU transfers and end-to-end GPU timing. In a separate CPU staging check on a memory-backed filesystem, the parallel reader still requested 598,016 bytes on the second pass for each model, including scale data and alignment. Expert codes and scales matched the source on both passes.

[PR #1](https://github.com/T8mars/Comfyui-Magi2-Lightning-T8/pull/1) set both caches to -1, including the VRAM cache which defaults to 0 in workflow 97. On an RTX 4090 D 48 GB with a 90 GiB container limit and an NFS model volume, the five-second 1.35bpw workflow above took 720.3 s with the v1.3.1 `linux_pread` reader and 429.7 s with direct reads. Decoded frames and audio were identical. One cold run each. This comparison covers Linux on NFS only.
