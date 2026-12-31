"""Per-clip resource planning for MAGI-2. No device discovery at import time."""
from dataclasses import replace
import logging
import math
import os

from .weights import Swap, _GIB, _available_ram, _canonical_device, _cuda_headroom

log = logging.getLogger(__name__)

_STEP_GIB = 0.125  # 128 MiB: exact binary fraction, bounds rounding loss without float drift.


def windows_async(device):
    """WDDM can page out a CUDA memory pool well before allocations fail."""
    if os.name != "nt" or getattr(device, "type", None) != "cuda":
        return False
    import torch
    get_backend = getattr(torch.cuda, "get_allocator_backend", None)
    return bool(get_backend and get_backend() == "cudaMallocAsync")


def trim_async_pool(device):
    if os.name != "nt" or getattr(device, "type", None) != "cuda":
        return
    import torch
    reserved = torch.cuda.memory_reserved(device)
    threshold, inactive = (.82,2) if windows_async(device) else (.89,4)
    if (reserved > threshold * torch.cuda.get_device_properties(device).total_memory
            and reserved - torch.cuda.memory_allocated(device) > inactive * _GIB):
        # Only at phase/layer boundaries after the staging reader is closed.
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()


def trim_resized_batch(device):
    """Release inactive native allocator pages before a different packed shape."""
    if os.name != "nt" or getattr(device, "type", None) != "cuda":
        return
    import torch
    total = torch.cuda.get_device_properties(device).total_memory
    reserved = torch.cuda.memory_reserved(device)
    if reserved > .75 * total and reserved - torch.cuda.memory_allocated(device) > 2 * _GIB:
        # Sequence binding happens after the previous layer reader has drained.
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()


def _floor_gib(value):
    return max(0, math.floor(value / _STEP_GIB) * _STEP_GIB)


def _batch_limits(vram_gib, spare, tokens):
    # A graph exported from a 96 GB server can ask for very large batches.
    # Reduce them on smaller devices and as longer clips fill the residuals.
    if vram_gib < 9 or spare < 4:
        return 8, 256
    if vram_gib < 17 or spare < 7:
        return 16, 512
    if 20 <= vram_gib < 33 and spare >= 10 and tokens <= 8192:
        return 64, 1024
    if vram_gib < 33 or spare < 10:
        return 32, 1024
    if vram_gib < 65 or spare < 13 or tokens > 65536:
        return 64, 2048
    return 128, 4096


def requested_limits(experts=0, chunk=0, prefetch=True, grouped=True, ram=-1, vram=-1):
    """Expand automatic UI values to upper bounds. Explicit zero caches stay off."""
    if ram < -1 or vram < -1 or chunk < 0:
        raise ValueError("Invalid MAGI-2 memory setting")
    return Swap(experts or 128, chunk or 4096, prefetch, grouped,
                512 if ram == -1 else ram, 256 if vram == -1 else vram)


def activation_reserve(tokens):
    # Keep a conservative allowance for residual streams, attention, the
    # portable fallback and allocator overhead, even when reusing Q.
    return max(8, math.ceil((4 + tokens * 128 / 1024**2) / _STEP_GIB) * _STEP_GIB)


def _match_clip_chunk(options, safe, tokens, vram_gib, sm):
    """Keep the 1024-row projection used by the original small clip.

    On the 24 GiB SM120, changing to a 512-row matmul changes BF16 results
    before routing. Leave the smaller expert batch and all cache limits intact.
    """
    if (sm == (12,0) and options.io_profile == "windows_nvme"
            and options.projection_policy == "per_clip" and options.ram_policy == "rotating_rows"
            and options.token_chunk >= 1024 and safe.token_chunk == 512
            and 32768 < tokens <= 61440 and 21 <= vram_gib < 33
            and vram_gib - safe.vram_cache_gb - tokens * 112 / 1024**2 >= 4.5):
        return replace(safe, token_chunk=1024)
    return safe


def fit_limits(options, tokens, ram_gib, vram_gib, *, retain=False):
    """Choose upper bounds from reclaimable memory, including any reusable cache."""
    reserve = activation_reserve(tokens) + (4 if retain else 0)
    # Leave space for the desktop, codec and allocator fragmentation. Keep
    # two streamed shards' worth of file cache on machines which can afford it.
    host_reserve = max(12, min(ram_gib / 2, 26))
    device_pool = 0.
    if (options.prefetch and not retain and
            (options.io_profile == "windows_nvme" or os.getenv("MAGI2_T8_WIN_STREAM_CACHE") == "1")):
        from .t8_io import windows_overlapped
        if windows_overlapped(options.io_profile):
            # Direct reads bypass the OS file cache. Keep 8 GiB for the
            # desktop plus one complete INT4 shard and transient buffers.
            host_reserve = min(host_reserve, 15)
            if (options.io_profile=="windows_nvme" and options.ram_policy=="rotating_rows"
                    and tokens<=32768 and ram_gib>=32 and options.ram_cache_gb>0):
                from . import t8_cache_io, t8_device_rows, t8_unmap
                if t8_unmap.enabled(options,"cuda") and t8_cache_io.supported(options.io_profile):
                    # A released mapping needs no full-shard page-cache allowance.
                    # Neither override is enabled by default. Recheck headroom
                    # for each allocation in addition to these graph-level caps.
                    host_reserve=t8_device_rows.reserve_gib(options.ram_policy,host_reserve)
                    if 20<=vram_gib<40:
                        device_pool=t8_device_rows.requested(options.ram_policy)
    ram = _floor_gib(min(ram_gib * .85, ram_gib - host_reserve))
    vram = _floor_gib(min(vram_gib * .83, vram_gib - reserve))
    if vram_gib < 13:
        vram = 0
    elif vram_gib < 40:
        vram = min(vram, _floor_gib(vram_gib / 2 + device_pool))
    ram = min(ram, options.ram_cache_gb)
    vram = min(vram, options.vram_cache_gb)

    spare = vram_gib - vram - tokens * 112 / 1024**2
    experts, chunk = _batch_limits(vram_gib, spare, tokens)
    return replace(options, experts_per_batch=min(experts, options.experts_per_batch),
                   token_chunk=min(chunk, options.token_chunk), ram_cache_gb=ram, vram_cache_gb=vram)


def _long_clip_chunk(options, safe, tokens, free_gib, sm):
    """Use larger linear projections without expanding the expert staging area.

    Measured only on SM120, with direct NVMe reads, one clip and full routing.
    The drawdown for the 81k-token FITQ test was under 9 GiB allocated. Respect
    smaller user chunk choices and reserve 10.25 GiB after the model cache.
    """
    if (sm == (12, 0) and options.token_chunk >= 512 and safe.token_chunk == 256
            and 78600 <= tokens <= 83000 and options.io_profile == "windows_nvme"
            and options.projection_policy == "per_clip" and options.prefetch
            and options.ram_policy == "fitq_stream" and not options.expert_banks
            and options.expert_policy == "full" and options.io_window == "wide256"
            and options.attention == "sage_fine" and options.fast_grouped_mm
            and options.int4_kernel == "auto" and safe.experts_per_batch <= 8
            and free_gib - safe.vram_cache_gb >= 10.25):
        return replace(safe, token_chunk=512)
    return safe


def plan_clip(options, tokens, device, session=None):
    target = _canonical_device(device)
    cpu, gpu = session.retained_gib(target) if session else (0, 0)
    ram_gib = _available_ram() / _GIB + cpu
    vram_gib = _cuda_headroom(target) / _GIB + gpu if target.type == "cuda" else 0
    safe = fit_limits(options, tokens, ram_gib, vram_gib, retain=session is not None)
    if target.type == "cuda" and safe.token_chunk == 512 and 32768 < tokens <= 61440:
        import torch
        if not torch.version.hip:
            safe = _match_clip_chunk(options, safe, tokens, vram_gib, torch.cuda.get_device_capability(target))
    if (target.type == "cuda" and session is None and options.ram_policy == "fitq_stream"
            and safe.token_chunk == 256 and 78600 <= tokens <= 83000):
        import torch
        if not torch.version.hip:
            safe = _long_clip_chunk(options, safe, tokens, vram_gib, torch.cuda.get_device_capability(target))
    if session is not None and cpu + gpu > 0:
        # Keep a warm session through small increases in available memory.
        # Shrinking limits always take precedence, even for one 128 MiB step.
        previous = session.retained_budget(target)
        if previous is not None:
            ram, vram = previous
            if (0 <= safe.ram_cache_gb - ram <= 1 and
                    0 <= safe.vram_cache_gb - vram <= .5):
                safe = replace(safe, ram_cache_gb=ram, vram_cache_gb=vram)
    log.info("MAGI-2 planned %d experts, %d tokens/chunk, RAM cache ≤ %g GiB and VRAM cache ≤ %g GiB "
             "for %d tokens with %.1f GiB available VRAM",
             safe.experts_per_batch, safe.token_chunk, safe.ram_cache_gb,
             safe.vram_cache_gb, tokens, vram_gib)
    return safe
