# 在两块 SSD 上并行加载专家权重

本文保留早期 Windows 双盘实验和历史编号。单盘或云端用户请看[当前推荐工作流](workflow-images.md)和 [Linux 缓存](linux.md)。

适用于 Windows、两块独立的本地 SSD、INT4 ConvRot 或 FITQ 2.25bpw 权重、`windows_nvme` 和预取开启的组合。可按当前模型选择局部副本、完整 FITQ 镜像或两种精度并行读取。副本布局和缓存选项不会改变模型的专家选择、注意力或时间步。

为 FITQ 建立局部副本时请把示例的模型路径换成 `models/magi2/MAGI-2-FITQ/2.25bpw`，为路由和副本分别选择新目录。先用 FITQ 本身收集计数。脚本会按 16 个路由头各自的真实文件偏移与行宽计算副本占用。请先运行 `--dry-run`，确认空间充足再复制。

使用下列命令时，在节点目录启动 PowerShell，选择 ComfyUI 的 Python，替换示例目录。环境变量只作用于从该窗口启动的进程。请用另一块物理盘，同一 SSD 的两个盘符通常共享带宽。预留足够空间给系统和其他应用。复制的权重仍受原模型许可约束。

## 在同一个 ComfyUI 实例中切换模型

已经建好 INT4 常用行副本和 FITQ 完整副本索引时，可以启用自动分配。先看下文的生成与校验步骤。用一个干净的 PowerShell 窗口，按实际路径填写两个值，然后从同一窗口启动 ComfyUI。

```powershell
$env:MAGI2_T8_AUTO_IO = (@{
    native_rows = "D:\models\int4-rows"
    fitq_index = "D:\models\fitq-mirror.json"
} | ConvertTo-Json -Compress)
```

模型在加载时确定读取方式。各实例独立保存设置，切换工作流不会改写进程环境变量。仅在启用预取且使用 `windows_nvme` 的 CUDA 任务中选择辅助读取。

| 采样报告中的 `auto_storage` | 权重读取 |
| --- | --- |
| `native` | INT4 读取原始分片，可由另一块盘供应部分常用行 |
| `fitq` | FITQ 主目录和完整的同版副本按实测速率分工 |
| `by_layer` | 按每层实际使用的专家格式，分别选用上面的读取方式 |
| `mixed` | 同层按专家分配精度，允许两个权重库并行读取。此模式不再借用副本 |

`auto_storage` 表示选择的方式。请另外核对 `stripe_bytes` 或 `mixed_parallel_layers_by_pass` 判断实际工作量。没有可用副本、内存余量不足或权重已在缓存中时，可能只有单路读取。两个路径都须为绝对本地路径。请勿同时设置手动分盘、压缩权重或读速限制变量。恢复原设置可关闭该实例，在新窗口启动。

## 两套完整 FITQ 的动态分工

已有两份相同的 2.25bpw 模型时，可让较快的盘承担读取，另一块盘提供部分数据。这个选项适合 44、45 的完整 FITQ 采样。主目录应该是 ComfyUI 在加载器中实际选中的目录。索引文件只记录路径、大小、修改时间、文件身份和校验值。首次校验会读取两盘的全部 36 对专家分片。

```powershell
python tools/verify_fitq_mirror.py --primary "D:\models\magi2\MAGI-2-FITQ\2.25bpw" --replica "E:\models\magi2\MAGI-2-FITQ\2.25bpw" --output "D:\models\fitq-mirror.json"
$env:MAGI2_T8_MIRROR_INDEX = "D:\models\fitq-mirror.json"
```

使用本机生成的索引。校验工具按节点附带的版本清单逐文件检查 SHA-256。任一个目录被移动、文件替换或者更换权重版本时，请重新校验并写入新的索引文件。给多位用户分享节点时不要附带本机索引。

- 每批从 30% 的副盘目标占比起步，按两边的服务时间调整。小于 16 MiB 的请求只从主盘读。每批最多把 64 MiB 分给副盘。
- 副盘读取发生异常时从主盘重新读取当前批。持续低速时暂时退出分工，十分钟后若同一轮采样仍在运行，可用一笔小请求探测。副盘文件不匹配或没有副盘时，保留主盘路径。
- 采样报告的 `stripe_bytes` 记录副盘实际提供的字节，`staged_reads` 还会列出两块盘各自的读取时间。两盘同时工作时，应直接看完整出片时间。
- 使用局部副本时 `MAGI2_T8_STRIPE_DIR` 优先。建议每次只启用一种双盘方案，换新终端即可恢复默认值。

## INT4 和 FITQ 分别放在两块盘

48、49 中的 `int4_priority` 开启后，同一层可能同时需要原始 INT4 和 FITQ 专家。可在启动 ComfyUI 的终端设置 `$env:MAGI2_T8_MIXED_READ = "1"`。两条队列分别读取两种精度，按头归约。先后顺序不改变每个分支在最终求和中的位置。

这项实验要求两套专家来自不同卷、Windows NVMe 预取、CUDA、有足够可用显存和内存。与局部副本、镜像索引、已打包模型或暂存限速一起使用时，按串行路径处理。它多用一套锁页内存与显存缓冲。显存紧张时请关闭此项。可以从 `mixed_parallel_layers_by_pass` 确认实际并行层数，`mixed_parallel_read_seconds` 按 INT4、FITQ 列出每条队列累计的读取用时，两个数可能重叠。

在 RTX 5090 Laptop 的第一个真实专家层输入上，23 组完整和筛选路由对照合计 15.23 秒降至 13.26 秒，21 组更快。各组 BF16 输出逐值一致。单次 PyTorch 新增显存的最高值从约 1,230 MiB 增至 1,901 MiB。首次编译和预热单列，未计入这 23 对。这里仅测单层，完整成片需另行比较。两种精度怎么分配依然会影响画面和声音。

## 根据已有任务选择高频专家

1. 选择可用的目录，设置 `$env:MAGI2_T8_TRACE_ROWS = 'D:\magi-profile'`，从该窗口启动 ComfyUI。运行有代表性的工作流，例如 15、17、21 或常用的多参工作流。全量路由更适合通用缓存。若只准备特定筛选策略，可以按实际策略收集。
2. 对于支持的预取路径，每个有磁盘读取的专家层按轮记录 4096 个计数，保存在分片名子目录，单个文件 16 KiB。不写入提示、帧或逐 token 的分配。路由统计也可能反映输入特征，宜本地保管。完全驻留 RAM 或显存的层可能没有计数，构建时只选有记录的层。退出这个测试实例后执行 `Remove-Item Env:MAGI2_T8_TRACE_ROWS`，停止写入统计。
3. 先用 `--dry-run` 查看空间，再建立并校验副本。原始文件保持不变。以下示例按第 8 至 37 层各 256 行构建，预计约 12.1 GB。全部 36 个专家层可用 `--layers all`。

```powershell
$model = 'E:\models\magi2\MAGI-2-INT4-ConvRot'
$dest = 'D:\magi-lanes'
$trace = 'D:\magi-profile'
python tools/stripe_experts.py --model $model --output $dest --layers 8-37 --row-traces $trace --rows 256 --dry-run
python tools/stripe_experts.py --model $model --output $dest --layers 8-37 --row-traces $trace --rows 256
python tools/stripe_experts.py --model $model --output $dest --layers 8-37 --verify
$env:MAGI2_T8_STRIPE_DIR = $dest
```

从当前 PowerShell 启动 ComfyUI。副本由 `.t8rows` 和对应的 `.json` 组成。按层写入并回读核验，拒绝覆盖已有副本。需要重新建立时使用空目录。开启 `hot_rows` 时优先把其他专家放进内存。缓存行与另一块盘的请求可以并发，重叠扇区要等读取完成后再复制。若要对照，可用 `$env:MAGI2_T8_OVERLAP_ROWS='0'` 关闭并发复制。

## 不收集路由的固定条带

使用上面的 `$model` 变量，在单独目录中，每 8 MiB 复制开头 1 MiB。适合读取分布变化较大的任务。整套 1/8 副本的实际字节数以预检输出为准。

```powershell
$dest = 'D:\magi-stripes'
python tools/stripe_experts.py --model $model --output $dest --layers all --period-mib 8 --width-mib 1 --dry-run
python tools/stripe_experts.py --model $model --output $dest --layers all --period-mib 8 --width-mib 1
python tools/stripe_experts.py --model $model --output $dest --layers all --verify
$env:MAGI2_T8_STRIPE_DIR = $dest
```

## 缓存随路由更新

在「专家策略」中选择 `rotating_rows`。使用 `windows_nvme`、CUDA 预取以及正数的内存和显存缓存预算，单盘和双盘均可。填入的数据来自模型实际读取的专家行，不需要事先处理模型。保留一层的缓存空间用来交接新旧行，最后一轮不再轮换。保留和替换只影响数据来源，不参与决定哪些专家用于计算。完整路由按访问次数排序，筛选路由按路由分数排序。读取已打包的压缩文件时不启用行轮换。

该选项也会尝试把同一分片上相邻的常驻投影和缩放系数合并读取、重复使用已解析的层数据，并异步回填内存。第一轮可能更慢，空间不足会减少缓存量。若低速来自固态盘长时间降速，应另行排查存储状态。可改回 `hot_rows` 固定首轮缓存，或者用 `standard` 保留原设置。

## 核验实际效果

- 查看 `replaced_rows`、`bulk_cache_hits`、`layer_cache_hits`，分别表示实际轮换的专家行数、合并读取命中次数和复用层数据的次数。短片、单轮或预算很小时可能为 0。

- 查看报告中的 `stripe_bytes`。大于 0 表示有请求从副本完成。这个值已经包含在 `direct_bytes` 内。另看 `row_fill_bytes`、`row_hit_bytes` 和 `overlapped_row_batches`。后者是确实同时提交过内存恢复和磁盘读请求的批次数。
- 同一轮从两块盘读取时，`staged_reads` 另列 `primary_bytes`、`secondary_bytes` 及各自的 `primary_seconds`、`secondary_seconds`。前两项合计是本轮的 `bytes`。耗时可以重叠，应看 `seconds` 了解该轮实际读盘总用时。只有副盘响应很快时，不再重置主盘的低速提示。
- 使用相同模型、分辨率、提示词、种子、步数、注意力、投影和路由策略交替测试，避免复用 ComfyUI 的成片缓存。把一次性构建、完整生成、采样和低速批次分开计时。更多零散小请求也可能降低性能。
- 缺少副本、文件标识变化或副本读取失败时使用原模型。加载时检查大小和文件身份，内容校验由 `--verify` 执行。若在别处移动、替换或升级了模型，先关闭副本并重新校验主权重。仅使用自己从可信分片本地建立的副本。
- 在新的 PowerShell 会话直接启动 ComfyUI，或执行 `Remove-Item Env:MAGI2_T8_STRIPE_DIR` 后重启，即可恢复单盘。此功能不要求修改 Windows、分区、驱动或模型目录。

## 连续运行的可选限速

本机有时在连续读取数百 GB 后，主盘读速从约 2.7 GB/s 降到约 0.06 GB/s，持续两到十多分钟。没有证据确定是过热、盘内维护还是其他原因。遇到类似情况可尝试对主盘设置较低的持续读取目标，并给短片留出一段不限速的额度。在启动 ComfyUI 的同一终端运行下列命令。

```powershell
$env:MAGI2_T8_PRIMARY_GBPS = "2.20"
$env:MAGI2_T8_BURST_GB = "90"
```

两项默认均不生效。启用第一项后，第二项缺省为 90 GB。按上述设置，进程首次可在 2.20 GB/s 基础上额外消耗 90 GB。空闲时逐渐补回，同时排队的任务共用额度。只计入 `windows_nvme` 专家暂存区的主盘数据。副盘和内存命中不消耗额度，Qwen、其他程序和操作系统的读取也不受控制。不会修改设备设置和系统服务。手动设置的是应用层目标，不保证盘速稳定或能避免降速。

已有的 `MAGI2_T8_MAX_GBPS` 针对两盘合计的单批传输。可单独使用，两种限制同时启用时按更长的等待值执行一次。主动等待记录在 `pacing_seconds`，已包含在采样与端到端耗时内。恢复默认时，在新终端中启动 ComfyUI 即可。

## 保留原始权重的实验开关

Windows 版在规划内存缓存时同时参考剩余物理内存和当前进程的[可用提交额度](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-memorystatusex)。系统管理的分页文件在[已提交量超过上限的 90%](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/how-to-determine-the-appropriate-page-file-size-for-64-bit-versions-of-windows)时可能扩容。为减少缓存触发扩容的机会，层缓存的常规 8 GiB 余量在提交额度较紧时按提交上限的十分之一预留，最多 16 GiB。这个估计不会修改系统设置，也不能限制其他程序的用量。

以下选项默认均关闭，按需在启动 ComfyUI 的进程中设置。其中一项的收益不能直接加到另一项上。更改缓存放置时，下一次打开保留缓存的加载器会重新建立对应布局。若要做复测，请同时记录系统可用内存、执行总耗时和生成文件内容。

| 环境变量 | 示例值 | 适用场景 |
| --- | --- | --- |
| `MAGI2_T8_EARLY_HOT` | `1` | 完整路由、固定 `hot_rows`、至少 8192 个位置。等固定缓存填充结束后，在注意力计算期间提前读取少量专家行。多读的行仍须等待路由，只有真正选中的专家才参与运算 |
| `MAGI2_T8_COPY_ACTIVE` | `batch` | 只把有效区间和尺度从固定内存传到显卡。平台缺少所需的 CUDA 批量复制接口时，自动按区间复制 |
| `MAGI2_T8_DEVICE_ROWS_GIB` | `3` | 使用 `rotating_rows` 时申请额外的常驻显存预算，存储完整 INT4 专家行。0 为关闭，预算最高 6 GiB，实际量受模型、序列长度和设备余量限制 |
| `MAGI2_T8_ROW_RESERVE_GIB` | `11` | 只在 Windows 直接读取、解除映射及 `rotating_rows` 等条件允许时，调整预留的主存。接受 10.5–15 GiB。内存紧张或有其他工作运行时请保留默认值 |

同一 RTX 5090 Laptop 上取前 8 层做短序列检查，固定 8 个时间点、4 次权重遍历、`routing_high`，限制实验流量。四次结果张量的 SHA-256 相同。单独加显存缓存后，两盘直接读取合计由 52.730 降至 51.515 GB。同时启用批量传输后，暂存区到显卡的复制量从 152.692 降至 64.360 GB。首次对照耗时 45.895 秒，加显存缓存 26.812 秒，叠加批量传输 26.372 秒，回到原设置 25.472 秒。首次运行有预热开销。该实验只能说明省了传输量，没有显示预热后的耗时优势。
