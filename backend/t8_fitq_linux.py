# SPDX-License-Identifier: Apache-2.0
"""POSIX FITQ rows. Keep Windows direct reads and Linux page-cache I/O separate."""
from __future__ import annotations

import logging
import os
import sys
import time
from concurrent.futures import wait

log = logging.getLogger(__name__)


def configure(cache, options):
    """Allow native FITQ caching only on an actual Linux pread path.

    Old workflows used windows_nvme as the only selectable accelerated profile.
    With O_DIRECT that profile shares the staging, bulk loading and unmapping
    of the Windows reader. linux_pread stays on the page-cache path.
    """
    from . import weights
    cache.fitq_pread = False
    if getattr(options, "fitq_residency", "off") == "off":
        return
    reason = None
    if getattr(options, "expert_banks", ()):
        reason = "混合专家模型不使用 FITQ 常驻缓存"
    elif not options.prefetch or cache.device.type != "cuda":
        reason = "需要 CUDA 和预取"
    elif options.expert_policy != "full":
        reason = "需要完整专家路由 full"
    elif (os.getenv("MAGI2_T8_HOT_ROWS", "1") != "1" or
          os.getenv("MAGI2_T8_GATHER", "1") == "0" or os.getenv("MAGI2_T8_PACK_DIR")):
        reason = "当前环境关闭了专家行缓存，或启用了独立打包目录"
    elif sys.platform.startswith("linux") and cache.direct_cache:
        if weights.torch.version.hip:
            reason = "当前只支持 NVIDIA CUDA"
    elif sys.platform.startswith("linux"):
        if options.io_profile not in ("windows_nvme", "linux_pread"):
            reason = "请选择 auto_nvme 并启用预取"
        elif weights._LIBC_PREAD is None:
            reason = "当前 Linux 运行库没有可用的 64 位 pread"
        elif weights.torch.version.hip:
            reason = "当前只支持 NVIDIA CUDA"
        else:
            cache.fitq_pread = True
    elif not cache.direct_cache:
        reason = "当前平台或配置未启用直接读取，请检查 auto_nvme 和预取"
    if reason:
        cache.fitq_cache_reason = reason
        log.info("T8 FITQ 未启用专家缓存，%s。", reason)
    else:
        cache.fitq_cache_backend = ("linux_pread" if cache.fitq_pread else
                                    "linux_direct" if sys.platform.startswith("linux") else "windows_nvme")
        log.info("T8 FITQ 专家缓存读取方式 %s，等待分配可用内存。", cache.fitq_cache_backend)


def _identity(fd):
    st = os.fstat(fd)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _fetch(read, fd, slab, pieces, pool, workers, threshold):
    """All tasks must retire before fallback can overwrite any part of the slab."""
    total = sum(n for _, n, _ in pieces)
    if pool is None or workers <= 1 or total < threshold:
        for pos, n, off in pieces:
            read(fd, slab, pos, n, off)
        return
    chunk = ((total + workers - 1) // workers + 4095) & ~4095
    jobs = []
    try:
        for pos, n, off in pieces:
            for delta in range(0, n, chunk):
                jobs.append(pool.submit(read, fd, slab, pos + delta,
                                        min(chunk, n - delta), off + delta))
    finally:
        if jobs:
            wait(jobs)
    for job in jobs:
        job.result()


def read_rows(staging, slab, pos, tensor, fd, off, rows, active, pool):
    """Fill exact byte intervals. Never publish a row from a short or stale read.

    Return False for an uncacheable tensor so the caller can do its normal
    contiguous pread. Scales continue to use their independent cache.
    """
    from .weights import _read_staged_file, _PARALLEL_COPY_MIN_BYTES
    bank, first = rows
    count, size = len(tensor), tensor.nbytes
    if (not count or not size or size % count or not tensor.is_contiguous()
            or pos < 0 or pos + size > slab.nbytes or off < 0):
        return False
    stride = size // count
    identity = _identity(fd)
    if bank.identity != identity or off + size > identity[2]:
        raise ValueError("FITQ shard changed while reading Linux expert rows")
    if active and (active[0] != count or not active[1] or
                   any(not 0 <= a < b <= count for a, b in active[1])):
        return False
    job = bank.plan(identity, off, first, count, stride, active)
    if job is None:
        return False
    missing = job.missing
    ranges = () if missing is False else (missing[1] if missing else ((0, count),))
    pieces = [(pos + a*stride, (b-a)*stride, off + a*stride) for a, b in ranges]
    total = sum(n for _, n, _ in pieces)
    if total:
        started = time.perf_counter()
        _fetch(_read_staged_file, fd, slab, pieces, pool,
               staging._copy_workers, _PARALLEL_COPY_MIN_BYTES)
        if _identity(fd) != identity:
            raise ValueError("FITQ shard changed during Linux expert read")
        staging.account_read(total, time.perf_counter() - started)
        staging.pace_read(total, started)
    # Rows outside the router's intervals have no token. Never pass bytes from
    # the previous batch or uninitialized CPU memory to a fallback decoder.
    if active:
        prev = 0
        for a, b in active[1]:
            if a > prev:
                slab[pos + prev*stride:pos + a*stride].zero_()
            prev = b
        if prev < count:
            slab[pos + prev*stride:pos + size].zero_()
    fills, hits = job.complete(memoryview(slab.numpy())[pos:pos + size],
                               pool=pool, workers=staging._copy_workers)
    staging.row_fill_bytes += fills
    staging.row_hit_bytes += hits
    staging.skipped_bytes += size - total - hits
    return True
