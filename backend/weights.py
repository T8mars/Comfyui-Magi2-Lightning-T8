# Modified by T8 from ComfyUI-MAGI2Wrapper: thread-local Windows readinto
# staging, bounded optional shard warming and mmap fallback on failed slices.
"""Read contiguous tiles of one MAGI-2 safetensors shard at a time."""
from __future__ import annotations

import ctypes
import errno
import json
import logging
import math
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

from .t8_io import (WindowsShard, windows_overlapped, windows_readinto,
                    windows_readahead_workers, sector_window)
from .t8_unmap import FileRows
from . import t8_535
from .unpack import fast_unpack

_GIB = 1024**3
_MIN_CACHE_BYTES = 1024**2
_WARM_CHUNK_BYTES = 8 * 1024**2
_WARM_LOOKAHEAD_CHUNKS = 4
_MIN_WARM_BYTES = 64 * 1024**2
_WARM_RESERVE_BYTES = 2 * _GIB
_EVICT_RESERVE_BYTES = 4 * _GIB
_PROGRESSIVE_EVICT_BYTES = 512 * 1024**2


def _container_available(root=Path("/sys/fs/cgroup")):
    """Bound cache growth by the actual group, including delegated Linux mounts."""
    if sys.platform != "linux" and not root.is_dir():
        return None
    from .t8_cgroup import available
    return available(root)


def _patched_host_available(total, path="/proc/meminfo"):
    """Host MemAvailable if psutil reports a smaller machine than the kernel does.

    Some container platforms replace psutil's totals with limit - memory.current,
    which counts reclaimable file cache as used. The pod limit is applied below
    from the cgroup itself, so take only the host's side from the kernel here.
    """
    if not sys.platform.startswith("linux") or not isinstance(total, int):
        return None
    try:
        with open(path, encoding="ascii") as file:
            info = {key: int(value.split()[0]) * 1024
                    for key, value in (line.split(":", 1) for line in file) if value.split()}
        return info["MemAvailable"] if total < info["MemTotal"] else None
    except (OSError, ValueError, KeyError):
        return None


def _available_ram(*, for_readahead=False):
    import psutil
    memory = psutil.virtual_memory()
    available = memory.available
    pod = _container_available()
    if pod is not None:
        host = _patched_host_available(getattr(memory, "total", None))
        return min(available if host is None else host, pod)
    if sys.platform == "win32" and not for_readahead:
        from . import t8_win_memory
        return t8_win_memory.cache_bound(available, t8_win_memory.snapshot())
    return available


def _readahead_capacity():
    return _available_ram(for_readahead=True)


def supports_readahead(profile="system"):
    if sys.platform == "win32":
        return windows_readahead_workers() > 0
    # Direct reads never look in the page cache. Do not read each shard twice.
    return (sys.platform.startswith("linux") and hasattr(os, "posix_fadvise")
            and not windows_overlapped(profile))


def _load_libc_io():
    """Return (pread_fn, memcpy_fn) for GIL-releasing host staging without OpenMP contention."""
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return None, None
    try:
        if sys.platform == "win32":
            return None, ctypes.memmove
        libc = ctypes.CDLL(None, use_errno=True)
        mc = getattr(libc, "memcpy", None)
        if mc is not None:
            mc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            mc.restype = ctypes.c_void_p
        pr = getattr(libc, "pread", None)
        if pr is not None:
            pr.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
            pr.restype = ctypes.c_ssize_t
        return pr, mc
    except OSError:
        return None, None


_LIBC_PREAD, _LIBC_MEMCPY = _load_libc_io()
_PARALLEL_COPY_MIN_BYTES = 2 * 1024**2


def _cgroup_cpu_quota(root=Path("/sys/fs/cgroup")):
    """Return effective CPU ceiling from Linux cgroup v2/v1 quota, or None if uncapped."""
    if not root.is_dir():
        return None
    try:
        v2 = root / "cpu.max"
        if v2.is_file():
            parts = v2.read_text().split()
            if len(parts) >= 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, math.ceil(quota / period))
            return None
        q_file = root / "cpu" / "cpu.cfs_quota_us"
        p_file = root / "cpu" / "cpu.cfs_period_us"
        if q_file.is_file() and p_file.is_file():
            quota = int(q_file.read_text().strip())
            period = int(p_file.read_text().strip())
            if quota > 0 and period > 0:
                return max(1, math.ceil(quota / period))
    except (OSError, ValueError):
        pass
    return None


def _effective_cpu_count():
    """Return usable CPU count respecting both affinity masks and Linux cgroup CPU quotas."""
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    quota = _cgroup_cpu_quota()
    if quota is not None:
        cores = min(cores, quota)
    return max(1, int(cores))


def _staging_copy_workers():
    """Bound host-to-pinned copy threads to avoid OpenMP/cgroup CFS throttling."""
    return max(1, min(6, _effective_cpu_count() // 2 or 1))


def _pread_exact(fd, dst_ptr, nbytes, offset):
    done = 0
    while done < nbytes:
        r = _LIBC_PREAD(fd, dst_ptr + done, nbytes - done, offset + done)
        if r > 0:
            done += r
        elif r < 0 and ctypes.get_errno() == errno.EINTR:
            continue
        else:
            raise OSError(ctypes.get_errno() or errno.EIO, "Short or failed pread")


def _read_staged_file(source, slab, start, size, file_offset):
    if isinstance(source, WindowsShard):
        # The contiguous CPU uint8 slab exposes its pinned storage without
        # copying. Keep that storage alive until each worker has returned.
        try:
            view = memoryview(slab.numpy())[start:start + size]
        except (RuntimeError, TypeError, BufferError) as error:
            raise OSError(errno.EIO, "Cannot expose pinned byte buffer") from error
        if len(view) != size:
            raise ValueError("MAGI-2 slice exceeds its staging buffer")
        source.readinto(view, file_offset)
    else:
        _pread_exact(source, slab.data_ptr() + start, size, file_offset)


def readahead_workers(device, cache):
    """Choose sequential read streams from effective CPU cores and available memory."""
    cores = _effective_cpu_count()
    if cores < 4:
        return 1
    ram, vram = cache.used_gib() if cache else (0, 0)
    total_ram = _readahead_capacity() / _GIB + ram
    # Leave CPU budget for BankReader's staging workers and the main thread so
    # concurrent warming and staging do not trigger cgroup CFS throttling.
    cpu_cap = max(2, cores - _staging_copy_workers() - 1)
    if windows_readahead_workers():
        return min(windows_readahead_workers(), cpu_cap)
    if cores >= 16 and _cuda_headroom(device) / _GIB + vram >= 48 and total_ram >= 128:
        target = 8
    elif cores >= 8 and total_ram >= 40:
        target = 6
    elif cores >= 4 and total_ram >= 20:
        target = 4
    else:
        target = 2
    return min(target, cpu_cap)


def _host_headroom():
    # Leave space for the OS, file cache, transient pinned batches and other apps.
    return max(0, _available_ram() - 8 * _GIB)


def _canonical_device(device):
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return target


def _cuda_headroom(device):
    """Usable free CUDA bytes respecting any active per-process allocator cap."""
    device = torch.device(device)
    if device.type != "cuda":
        return 0
    free, total = torch.cuda.mem_get_info(device)
    fraction = getattr(torch.cuda, "get_per_process_memory_fraction", lambda d: 1.0)(device)
    headroom = min(free + torch.cuda.memory_reserved(device), total * fraction)
    return int(max(0, headroom - torch.cuda.memory_allocated(device)))


@dataclass(frozen=True)
class Swap:
    experts_per_batch: int = 16
    token_chunk: int = 512
    prefetch: bool = True
    fast_grouped_mm: bool = True
    ram_cache_gb: float = 0
    vram_cache_gb: float = 0
    int4_kernel: str = "auto"
    attention: str = "dense"
    io_profile: str = "system"
    expert_policy: str = "full"
    io_window: str = "auto"
    ram_policy: str = "standard"
    projection_policy: str = "packed"
    expert_banks: tuple = ()
    int4_layers: tuple = ()
    int4_opening: int = 0
    int4_priority: str = "off"
    fitq_dense: str = "bf16"
    fitq_experts: str = "bf16"
    fitq_qk_rope: str = "auto"
    fitq_precision_window: str = "all"
    fitq_residency: str = "off"

    def __post_init__(self):
        from .t8_attention import MODES
        from .t8_routing import BUDGETS
        from .t8_guided_routing import PLANS
        from .t8_hybrid import check_precision,priority
        if any(p not in ("bf16","int8","fp8") for p in (self.fitq_dense,self.fitq_experts)):
            raise ValueError("FITQ projections require bf16, int8 or fp8")
        if self.fitq_residency not in ("off","heads","frequency","auto"):
            raise ValueError("Unknown FITQ expert cache policy")
        if self.fitq_residency!="off" and self.ram_policy!="fitq_stream":
            raise ValueError("Resident FITQ experts require the FITQ core streaming path")
        if self.fitq_precision_window not in ("all","middle"):
            raise ValueError("FITQ precision window must be all or middle")
        if self.fitq_qk_rope not in ("auto","torch"):
            raise ValueError("FITQ QK/RoPE must be auto or torch")
        check_precision(self.int4_layers,self.int4_opening)
        if (priority(self.int4_priority) or self.int4_layers or self.int4_opening) and not self.expert_banks:
            raise ValueError("分层精度只适用于 INT4 主干和 FITQ 专家的混合加载。")
        if self.expert_banks:
            from .t8_hybrid import check_files
            check_files(self.expert_banks)
        if self.expert_policy != "full" and self.expert_policy not in BUDGETS and self.expert_policy not in PLANS:
            raise ValueError("Unknown MAGI-2 expert policy")
        if self.io_window not in ("auto","standard","exact","wide128","wide256"):
            raise ValueError("Unknown MAGI-2 expert read window")
        if self.ram_policy not in ("standard","hot_rows","compressed","rotating_rows","fitq_stream"):
            raise ValueError("Unknown MAGI-2 RAM cache policy")
        if self.projection_policy not in ("packed","per_clip"):
            raise ValueError("Unknown MAGI-2 projection policy")
        if self.attention not in MODES:
            raise ValueError("Unknown T8 attention backend")
        if self.io_profile not in ("system", "windows_nvme", "linux_pread", "buffered"):
            raise ValueError("Unknown T8 storage profile")
        if self.int4_kernel not in ("auto", "unpack", "fused", "approx", "w4a8", "dual8","aligned"):
            raise ValueError("Choose auto, unpack, fused, approx, w4a8, dual8 or aligned for the INT4 kernel")
        if min(self.ram_cache_gb, self.vram_cache_gb) < 0:
            raise ValueError("Cache sizes cannot be negative")
        if not 1 <= self.experts_per_batch <= 128 or self.token_chunk < 1:
            raise ValueError("Invalid expert batch or token chunk size")


def inspect_checkpoint(root, layers=40):
    """Validate all file references up front without reading tensor payloads."""
    from .t8_checkpoint import FITQ_MANIFEST, inspect_fitq
    root = Path(root)
    if (root / FITQ_MANIFEST).is_file():
        return inspect_fitq(root, layers)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"Missing {index}. Download a complete MAGI-2 model folder.")
    keys = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    files = []
    for i in range(-1, layers):
        prefix = "block.layers.%d." % i
        names = {path for k, path in keys.items() if k.startswith(
            ("pre_adapter.", "post_adapter.") if i == -1 else prefix)}
        if len(names) != 1:
            raise ValueError(f"Expected one shard for {'adapters' if i < 0 else prefix}, found {len(names)}")
        name, = names
        if not name.endswith(".safetensors") or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid MAGI-2 shard filename {name}")
        file = root / name
        if not file.is_file():
            raise FileNotFoundError(f"Incomplete MAGI-2 download, missing {file}")
        # A partial download should fail before Qwen or a denoising pass runs.
        try:
            with safe_open(file, framework="pt", device="cpu") as f:
                if set(f.keys()) != {k for k, v in keys.items() if v == name}:
                    raise ValueError(f"Shard and index disagree for {name}")
        except SafetensorError as error:
            raise ValueError(f"Cannot read MAGI-2 shard {file}: {error}") from error
        files.append(file)
    return files


@lru_cache(maxsize=8)
def _hadamard(device, dtype):
    h = 1 - 2 * torch.eye(4, device="cpu").flip(1)
    h = torch.kron(h, h)
    return (torch.kron(h, h) / 16).to(device=device, dtype=dtype)


def rotate(x):
    """ConvRot is orthogonal. Rotate the much smaller input instead of the weights."""
    return torch.mm(x.reshape(-1, 256), _hadamard(x.device, x.dtype)).view_as(x)


@lru_cache(maxsize=8)
def _levels(device):
    mag = (0., .5, 1., 1.5, 2., 3., 4., 6.)
    return torch.tensor(mag + tuple(-v for v in mag), device=device, dtype=torch.float32)


AUX = {
    **t8_535.PARTS,
    "int8_tensorwise": ("weight_scale",),
    "convrot_w4a4": ("weight_scale",),
    "asym_w4a8_int8": ("weight_s_rel", "weight_s_channel", "weight_codebook"),
    "nvfp4": ("weight_scale", "weight_scale_2"),
    "bf16": (),
}


def is_shared_part(fmt, part_idx, is_bank=True):
    """Lookup tables have no expert axis. NVFP4 flat scales are also global."""
    if fmt==t8_535.PAIR:
        return part_idx in (2,3)
    if fmt in ("asym_w4a8_int8",t8_535.DOWN):
        return part_idx==3
    return fmt=="nvfp4" and not is_bank and part_idx==2


def unpack(fmt, data):
    """Return dense BF16 in the stored basis. Expert dimensions are preserved."""
    q, *aux = data
    if fmt == "bf16":
        return q
    fused = fast_unpack(fmt, data)
    if fused is not None:
        return fused
    if fmt in t8_535.PARTS:
        return t8_535.decode(fmt,data)
    if fmt == "int8_tensorwise":
        return (q.float() * aux[0]).bfloat16()
    if fmt == "convrot_w4a4":
        if q.device.type == "cpu":
            from .t8_native import convrot
            native = convrot(q, aux[0])
            if native is not None:
                return native
        v = torch.stack(((q << 4) >> 4, q >> 4), -1).flatten(-2)
        return v.float().mul_(aux[0].unsqueeze(-1)).bfloat16()
    if fmt == "nvfp4":
        tiles, scale = aux
        rows, cols = tiles.shape[-2:]
        s = tiles.view(torch.uint8).reshape(-1, rows // 128, cols // 4, 32, 4, 4)
        s = s.permute(0, 1, 4, 3, 2, 5).reshape(-1, rows, cols).view(torch.float8_e4m3fn)
        s = s.float().mul_(scale.reshape(-1, 1, 1))
        codes = torch.stack((q >> 4, q & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), _levels(q.device)[:, None])
        return v.view(*s.shape, 16).mul_(s[..., None]).reshape(*q.shape[:-1], -1).bfloat16()
    if fmt == "asym_w4a8_int8":
        relative, channel, lut = aux
        codes = torch.stack((q & 15, (q >> 4) & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), lut[:, None]).view(*relative.shape, 16)
        v.mul_(relative.float()[..., None]).round_().clamp_(-127, 127)
        return v.flatten(-2).mul_(channel[..., None]).bfloat16()
    raise ValueError(f"Unsupported MAGI-2 format {fmt}")


class HostCache:
    """Hold packed tensors across steps in optional VRAM and host memory budgets.

    Use a fixed set of weights, as rotating LRU caches have no hits with
    repeated sequential passes over a model larger than host RAM.
    """
    def __init__(self, budget_gb, vram_gb=0, device="cpu"):
        self.remaining = int(budget_gb * _GIB)
        self.device = torch.device(device)
        self.vram_remaining = 0
        if vram_gb and self.device.type == "cuda":
            headroom = _cuda_headroom(self.device) - 8 * _GIB
            self.vram_remaining = int(max(0, min(vram_gb * _GIB, headroom)))
        self.tensors = {}
        self._gpu_keys = None
        self.direct_cache = False
        self.direct_cache_bytes = 0
        self.bulk = None
        self.ram_codec = False
        self._ram_missed = set()
        self.row_limit = 0
        self.device_row_limit = 0
        self.row_layers = {}
        self.row_pool = None
        self.rotate_rows = False
        self.raw_in_ram = self.packed_in_ram = 0
        self.frozen = False
        self.ram_used = self.vram_used = 0

    def plan_int4(self, files, profile="system", *, ram_policy="standard"):
        """Keep synchronous projections and scales local before streaming expert banks.

        Only plan the known per-row ConvRot layout. Compute actual byte costs
        from the headers so a partial checkpoint never reserves absent layers.
        """
        from .t8_cache_io import supported
        self.direct_cache = supported(profile)
        self.ram_codec = (self.direct_cache and self.device.type == "cuda"
                          and os.getenv("MAGI2_T8_RAM_CODEC","1" if ram_policy == "compressed" else "0") == "1")
        default = "1" if self.direct_cache else "0"
        if not self.vram_remaining or os.getenv("MAGI2_T8_CACHE_PLAN", default) != "1":
            return
        entries = []
        mixed_width = False
        for file in files:
            try:
                stat = file.stat()
                offsets = _tensor_offsets(str(file), stat.st_size, stat.st_mtime_ns)
            except OSError:
                return
            if not offsets:
                return
            if any(k.endswith(".weight_lut5") for k in offsets):
                # A bank has either two independent tables or a high-bit
                # plane. The INT4 row cache and entropy model cannot own it.
                mixed_width = True
                self.ram_codec = False
            for meta in offsets:
                if (self.direct_cache and meta.endswith((".linear_g.weight", ".router.weight",
                         ".mhc_attn.proj.weight", ".mhc_mlp.proj.weight"))):
                    a, b = offsets[meta]
                    entries.append((0, meta, b - a))
                if not meta.endswith(".comfy_quant"):
                    continue
                prefix = meta.removesuffix(".comfy_quant")
                expert = ".moe_mlp.W_" in prefix
                for suffix in (".weight", ".weight_scale"):
                    key = prefix + suffix
                    if key not in offsets:
                        return
                    a, b = offsets[key]
                    rank = 0 if not expert else 1 if suffix == ".weight_scale" else 2
                    entries.append((rank, key, b-a))
        if not entries:
            return
        remaining = self.vram_remaining
        self._gpu_keys = set()
        rotating = "1" if ram_policy == "rotating_rows" else "0"
        if self.direct_cache and os.getenv("MAGI2_T8_BULK_CACHE",rotating) == "1":
            from .t8_bulk import BulkCache
            self.bulk = BulkCache()
        from .t8_device_rows import requested, count as device_slots
        device_pool = (requested(ram_policy) if self.direct_cache and not self.ram_codec
                       and self.remaining and not os.getenv("MAGI2_T8_PACK_DIR") else 0.)
        for rank, key, size in sorted(entries, key=lambda x: x[0]):
            if (device_pool or mixed_width) and rank == 2:
                # Keep both row-addressable banks file backed. The remaining
                # allocation is reserved for actual selected experts only.
                continue
            if size <= remaining:
                self._gpu_keys.add(key)
                remaining -= size
        if (not mixed_width and self.direct_cache and not self.ram_codec and self.remaining
                and os.getenv("MAGI2_T8_HOT_ROWS","1" if ram_policy in ("hot_rows","rotating_rows") else "0") == "1"
                and not os.getenv("MAGI2_T8_PACK_DIR")):
            from .t8_hot_rows import row_budget
            self.rotate_rows = os.getenv("MAGI2_T8_RING_ROWS", rotating) == "1"
            self.row_limit = row_budget(entries,self._gpu_keys,self.remaining,self.rotate_rows)
            if self.row_limit and device_pool:
                self.device_row_limit=device_slots(entries,remaining,device_pool)

    def limits_gib(self):
        """Effective startup budgets. Host headroom is also checked on every insertion."""
        ram = min(self.remaining, _host_headroom()) if self.remaining else 0
        return ram / _GIB, self.vram_remaining / _GIB

    def used_gib(self):
        # A safety stop can zero a remaining budget without using it.
        return self.ram_used / _GIB, self.vram_used / _GIB

    def _read_direct(self, source, key, value):
        if not (source and self.direct_cache and value.nbytes >= _MIN_CACHE_BYTES):
            return None
        from .t8_cache_io import load_tensor
        path = Path(source)
        stat = path.stat()
        offsets = _tensor_offsets(str(path), stat.st_size, stat.st_mtime_ns)
        buf = load_tensor(path, stat, offsets.get(key), value) if offsets else None
        if buf is not None:
            self.direct_cache_bytes += value.nbytes
        return buf

    def get(self, handle, key, *, source=None):
        if key in self.tensors:
            if self.packed_in_ram:
                from .t8_ram import Bank
                if isinstance(self.tensors[key], Bank):
                    # Keep the original shape and a valid fallback for
                    # consumers not using the paired staging pipeline.
                    return handle.get_tensor(key)
            return self.tensors[key]
        value = handle.get_tensor(key)
        planned = self._gpu_keys is not None and key in self._gpu_keys
        if self.frozen or (not planned and value.nbytes < _MIN_CACHE_BYTES
                           and not key.endswith(".s_row")):
            return value
        if (self._gpu_keys is None or planned) and value.nbytes <= self.vram_remaining:
            try:
                # Avoid a transient multi-GiB CPU allocation on a VRAM-only host.
                buf = self._read_direct(source, key, value) if value.nbytes <= 512 * 1024**2 else None
                self.tensors[key] = (buf if buf is not None else value).to(self.device)
                self.vram_remaining -= value.nbytes
                self.vram_used += value.nbytes
                return self.tensors[key]
            except torch.cuda.OutOfMemoryError:
                self.vram_remaining = 0
                logging.getLogger(__name__).warning("Stopping MAGI-2 VRAM cache growth")
        if (self.row_limit and source and key.endswith((".moe_mlp.W_gate_up.weight",".moe_mlp.W_down.weight"))
                and value.ndim == 3 and value.shape[0] == 4096):
            return value
        if (self.ram_codec and source and key.endswith((".moe_mlp.W_gate_up.weight",".moe_mlp.W_down.weight"))
                and key.removesuffix(".weight")+".weight_lut5" not in handle.keys()):
            from . import t8_ram
            if (value.nbytes not in self._ram_missed
                    and t8_ram.eligible(value,self.remaining,_host_headroom())):
                try:
                    raw = self._read_direct(source,key,value)
                    if raw is not None:
                        coded = t8_ram.compress(raw,self.device,self.remaining)
                        if coded is not None:
                            self.tensors[key] = coded
                            self.remaining -= coded.nbytes
                            self.ram_used += coded.nbytes
                            self.raw_in_ram += value.nbytes
                            self.packed_in_ram += coded.nbytes
                            return value
                        # Remaining capacity only shrinks. Do not reread an
                        # entire plane every layer to try saving a few MiB.
                        self._ram_missed.add(value.nbytes)
                        if value.nbytes <= self.remaining:
                            self.tensors[key] = raw
                            self.remaining -= value.nbytes
                            self.ram_used += value.nbytes
                            return raw
                        return value
                except (ImportError,OSError,RuntimeError,ValueError,AttributeError,MemoryError) as exc:
                    logging.getLogger(__name__).warning("Retaining standard MAGI-2 RAM weights: %s",exc)
                    self.ram_codec = False
                finally:
                    raw = None
        # The first streaming pass also calls get() for each core matrix.
        # Once the expert budget is split off, a second attempt to admit a
        # spilled projection would evict the later layers' reserved rows.
        # Honor existing entries and planned GPU admissions above, and keep
        # the exact s_row tensors covered by the separate scales allowance.
        if getattr(self, "fitq_core_sealed", False) and not key.endswith(".s_row"):
            return value
        if value.nbytes > self.remaining:
            return value
        if _host_headroom() < value.nbytes:
            logging.getLogger(__name__).warning("Stopping MAGI-2 host cache growth to preserve free RAM")
            # A later, smaller tensor can still fit in the GPU cache.
            self.remaining = 0
            self.frozen = self.vram_remaining < _MIN_CACHE_BYTES
            return value
        direct = self._read_direct(source, key, value)
        if direct is not None:
            self.tensors[key] = direct
        elif isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.is_contiguous() and _LIBC_MEMCPY is not None and value.nbytes >= _PARALLEL_COPY_MIN_BYTES:
            dst = torch.empty_like(value)
            nw = _staging_copy_workers()
            if nw > 1:
                nb = value.nbytes
                ch = ((nb + nw - 1) // nw + 4095) & ~4095
                src_ptr, dst_ptr = value.data_ptr(), dst.data_ptr()
                with ThreadPoolExecutor(max_workers=nw, thread_name_prefix="magi-cache") as pool:
                    futs = []
                    o = 0
                    while o < nb:
                        sz = min(ch, nb - o)
                        futs.append(pool.submit(_LIBC_MEMCPY, dst_ptr + o, src_ptr + o, sz))
                        o += sz
                    for fut in futs:
                        fut.result()
            else:
                _LIBC_MEMCPY(dst.data_ptr(), value.data_ptr(), value.nbytes)
            self.tensors[key] = dst
        else:
            self.tensors[key] = value.clone()
        self.remaining -= value.nbytes
        self.ram_used += value.nbytes
        return self.tensors[key]


@lru_cache(maxsize=64)
def _tensor_offsets(path_str, size, mtime_ns):
    """Cached safetensors key -> (abs_start, abs_end) map for direct pread staging."""
    try:
        with open(path_str, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return None
            header_len, = struct.unpack("<Q", raw_len)
            if header_len > min(size - 8, 100_000_000):
                return None
            header = json.loads(f.read(header_len).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return None
    if not isinstance(header, dict):
        return None
    base = 8 + header_len
    out = {}
    for k, info in header.items():
        if k == "__metadata__" or not isinstance(info, dict):
            continue
        offs = info.get("data_offsets")
        if offs and len(offs) == 2:
            a, b = base + int(offs[0]), base + int(offs[1])
            if 0 <= a <= b <= size:
                out[k] = (a, b)
    return out


class Matrix:
    """Tensor, mapped, or direct-file storage sliced by row or whole expert."""
    def __init__(self, handle, key, shape, cache=None, *, source=None):
        self.shape = tuple(shape)
        self.bank = len(shape) == 3
        prefix = key if self.bank else key.removesuffix(".weight")
        self.prefix = prefix
        meta = prefix + ".comfy_quant"
        if meta in handle.keys():
            cfg = json.loads(bytes(handle.get_tensor(meta).tolist()))
            self.fmt = cfg["format"]
            if self.fmt not in AUX or cfg.get("convrot_groupsize", 256) != 256:
                raise ValueError(f"Unknown MAGI-2 quantization for {key}: {cfg}")
            if self.bank and cfg["num_experts"] != shape[0]:
                raise ValueError(f"Incorrect expert count in {key}")
            names = [prefix + "." + s for s in ("weight", *AUX[self.fmt])]
        else:
            self.fmt = "bf16"
            names = [key]
        self.names = names
        self.parts = []
        for name in names:
            part = None
            if self.bank and self.fmt=="convrot_w4a4" and windows_readinto():
                from .t8_win_maps import direct
                part = direct(handle,name,source,cache,shape[0])
            if part is None:
                part = cache.get(handle, name, source=source) if cache else handle.get_tensor(name)
            self.parts.append(part)
        self.row_owner = cache if (self.bank and getattr(cache,"row_limit",0)) else None
        self.packed_cpu = None
        if self.bank and cache and cache.packed_in_ram:
            from .t8_ram import Bank
            value = cache.tensors.get(names[0])
            if isinstance(value,Bank):
                self.packed_cpu = value
        packed = self.fmt in ("nvfp4", "convrot_w4a4", "asym_w4a8_int8",t8_535.DOWN)
        expected = (*self.shape[:-1], self.shape[-1] // (2 if packed else 1))
        if self.fmt in t8_535.PARTS:
            if (t8_535.arguments(self.fmt,self.parts) is None
                    or t8_535.shape(self.fmt,self.parts[0])!=self.shape):
                raise ValueError(f"Incorrect SwiGLU-535 weight or lookup shape in {key}")
            expected = self.parts[0].shape
        if tuple(self.parts[0].shape) != expected:
            raise ValueError(f"Incorrect shape in {key}: expected {expected}")
        self.rotated = self.fmt in ("convrot_w4a4", "int8_tensorwise", "asym_w4a8_int8",*t8_535.PARTS)
        self._file_parts = None
        self._source_stat = None
        if source is not None and self.bank and (_LIBC_PREAD is not None or windows_readinto()):
            path = Path(source)
            try:
                st = path.stat()
                offsets = _tensor_offsets(str(path), st.st_size, st.st_mtime_ns)
            except OSError:
                offsets = None
            if offsets:
                cached = cache.tensors if cache is not None else ()
                specs = []
                any_file = False
                for i, (name, t) in enumerate(zip(names, self.parts)):
                    shared = is_shared_part(self.fmt,i,self.bank)
                    if isinstance(t,FileRows):
                        if (name in cached or shared or t.path!=str(path)
                                or offsets.get(name)!=(t.offset,t.offset+t.nbytes)
                                or t.identity!=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)):
                            raise OSError("Invalid MAGI-2 direct row source")
                        specs.append((t.path,t.offset,t.stride,False))
                        any_file=True
                        continue
                    if (name not in cached and isinstance(t, torch.Tensor)
                            and t.device.type == "cpu" and t.is_contiguous() and t.nbytes
                            and name in offsets):
                        a, b = offsets[name]
                        if b - a == t.nbytes and (shared or (t.shape[0] > 0 and t.nbytes % t.shape[0] == 0)):
                            row_bytes = 0 if shared else t.nbytes // t.shape[0]
                            specs.append((str(path), a, row_bytes, shared))
                            any_file = True
                            continue
                    specs.append(None)
                if any_file:
                    self._file_parts = tuple(specs)
                    self._source_stat = st

    def release_map(self, cache):
        """Let Windows close the section object before asynchronous reads."""
        if self.bank:
            if self.fmt != "convrot_w4a4" or self.packed_cpu is not None or self._file_parts is None:
                return
            self.parts = [FileRows.from_part(spec, self._source_stat, t)
                          if spec is not None and not isinstance(t,FileRows) else t
                          for spec, t in zip(self._file_parts, self.parts)]
            return
        # Only nonexpert projections outside VRAM and HostCache may retain
        # the mapping. Keep their data local if the host has enough space.
        for i, (name, t) in enumerate(zip(self.names, self.parts)):
            if t.device.type != "cpu" or (cache is not None and name in cache.tensors):
                continue
            if t.nbytes > 256 * 1024**2 or t.nbytes > _host_headroom():
                continue
            try:
                self.parts[i] = t.clone()
            except (RuntimeError, MemoryError):
                # Safe to keep the mapping. Only the optimization is lost.
                break

    def read_file_specs(self, begin, end):
        """Return per-part (path_str, abs_offset, nbytes) for uncached file-backed slices, or None."""
        if self._file_parts is None:
            return None
        out = []
        for spec, t in zip(self._file_parts, self.parts):
            if spec is None:
                out.append(None)
            else:
                path_str, base_off, row_bytes, shared = spec
                if shared:
                    out.append((path_str, base_off, t.nbytes))
                else:
                    out.append((path_str, base_off + begin * row_bytes, (end - begin) * row_bytes))
        return out

    def read(self, begin, end, pin=False):
        result = []
        for i, t in enumerate(self.parts):
            shared = is_shared_part(self.fmt,i,self.bank)
            part = t if shared else t[begin:end]
            result.append(part.pin_memory() if pin and part.device.type == "cpu" else part)
        return result

    def materialize(self, start, end, device):
        # Bound peak scratch for the large dense GLUs. All projection widths
        # and modality boundaries in MAGI-2 align with the NVFP4 scale tiles.
        k = self.shape[-1]
        rows = max(128, (16 * 1024**2 // k // 128) * 128)
        if self.fmt==t8_535.PAIR and not self.bank:
            # The gate and up halves are packed into the same byte. A
            # projection slice can cross the join at an arbitrary row.
            q,s,g,u = self.parts
            out = torch.empty(end-start,k,device=device,dtype=torch.bfloat16)
            pos = start
            while pos<end:
                h,offset = divmod(pos,len(q))
                stop = min(end,pos+min(1024,len(q)-offset))
                v = q[offset:offset+stop-pos].to(device)
                code = v>>5 if h else v&31
                terms = (u if h else g).to(device)[code.long()]
                out[pos-start:stop-start].copy_(terms.float()*s[pos:stop,None].to(device))
                pos = stop
            return out
        if end - start <= rows:
            data = [v.to(device) for v in self.read(start, end)]
            return unpack(self.fmt, data)
        out = torch.empty((end - start, k), device=device, dtype=torch.bfloat16)
        for pos in range(start, end, rows):
            stop = min(end, pos + rows)
            data = [v.to(device) for v in self.read(pos, stop)]
            out[pos-start:stop-start].copy_(unpack(self.fmt, data))
        return out

    def apply(self, x, start, end):
        w = self.materialize(start, end, x.device)
        return torch.nn.functional.linear(rotate(x) if self.rotated else x, w)


@lru_cache(maxsize=8)
def _copy_stream(device):
    # Reuse the same CUDA allocator pool for all heads, layers and steps.
    return torch.cuda.Stream(device=device)


def evict_file(path):
    """Best-effort hint to drop a consumed shard from the OS page cache."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        with open(path, "rb") as f:
            fadvise(f.fileno(), 0, 0, dontneed)
    except OSError:
        pass


def evict_ranges(path, ranges):
    """Best-effort hint to drop specific consumed byte intervals from the OS page cache."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None or not ranges:
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            for a, b in ranges:
                if b > a:
                    fadvise(fd, a, b - a, dontneed)
        finally:
            os.close(fd)
    except OSError:
        pass


def _tensor_ranges(path, size):
    """Absolute safetensors payload offsets for optional page-cache hints."""
    try:
        with open(path, "rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            if length > min(size - 8, 100_000_000):
                return None
            header = json.loads(f.read(length).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return None
    if not isinstance(header, dict):
        return None
    base = 8 + length
    spans = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if not (isinstance(offsets, list) and len(offsets) == 2 and
                all(isinstance(n, int) for n in offsets) and 0 <= offsets[0] <= offsets[1] <= size - base):
            return None
        if offsets[0] != offsets[1]:
            spans[key] = (base + offsets[0], base + offsets[1])
    return spans


def uncached_file_ranges(path, cached_keys=None, *, min_gap=None, min_bytes=None):
    """Return merged [start, end) byte intervals of tensors in path not present in cached_keys."""
    if min_gap is None:
        min_gap = _WARM_CHUNK_BYTES
    if min_bytes is None:
        min_bytes = _MIN_WARM_BYTES
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size < min_bytes:
        return []
    if not cached_keys:
        return [(0, size)]
    offsets = _tensor_ranges(path, size)
    if offsets is None:
        return [(0, size)]
    spans = [span for name, span in offsets.items() if name not in cached_keys]
    # Check raw uncached payload before gap merging so small non-cached params
    # straddling cached matrices never trigger warming of a cached shard.
    if sum(b - a for a, b in spans) < min_bytes:
        return []
    return _merge_ranges(spans, min_gap)


def _merge_ranges(ranges, min_gap=0):
    """Coalesce overlapping or adjacent [start, end) byte intervals."""
    clean = sorted((a, b) for a, b in ranges if b > a)
    if not clean:
        return []
    merged = [clean[0]]
    for a, b in clean[1:]:
        pa, pb = merged[-1]
        if a <= pb + min_gap:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _intersect_ranges(ranges, mask):
    """Return sorted byte intervals present in both sorted interval lists."""
    out = []
    i = j = 0
    while i < len(ranges) and j < len(mask):
        a1, b1 = ranges[i]
        a2, b2 = mask[j]
        lo = max(a1, a2)
        hi = min(b1, b2)
        if hi > lo:
            out.append((lo, hi))
        if b1 <= b2:
            i += 1
        else:
            j += 1
    return out


def _subtract_ranges(ranges, cut):
    """Return sorted byte intervals in ranges with all intervals in cut removed."""
    if not cut:
        return list(ranges)
    out = []
    j = 0
    for a, b in ranges:
        cur = a
        while j < len(cut) and cut[j][1] <= cur:
            j += 1
        k = j
        while k < len(cut) and cut[k][0] < b:
            ca, cb = cut[k]
            if ca > cur:
                out.append((cur, ca))
            cur = max(cur, cb)
            if cur >= b:
                break
            k += 1
        if cur < b:
            out.append((cur, b))
    return out


def _slice_ranges(ranges, limit):
    """Split ordered byte ranges into (prefix up to limit bytes, remaining suffix)."""
    taken = []
    rest = []
    remain = max(0, int(limit))
    for a, b in ranges:
        span = b - a
        if span <= 0:
            continue
        if remain <= 0:
            rest.append((a, b))
        elif span <= remain:
            taken.append((a, b))
            remain -= span
        else:
            mid = a + remain
            taken.append((a, mid))
            rest.append((mid, b))
            remain = 0
    return taken, rest


def _partition_ranges(ranges, parts):
    """Partition non-empty ranges evenly into parts contiguous sub-lists."""
    total = sum(b - a for a, b in ranges)
    if total <= 0:
        return []
    parts = max(1, int(parts))
    if parts == 1:
        return [list(ranges)]
    out = []
    idx = 0
    pos = ranges[0][0]
    for p in range(parts):
        want = total * (p + 1) // parts - total * p // parts
        bucket = []
        while want > 0 and idx < len(ranges):
            a, b = ranges[idx]
            start = max(a, pos)
            take = min(b - start, want)
            if take > 0:
                bucket.append((start, start + take))
                want -= take
                pos = start + take
            if pos >= b:
                idx += 1
                pos = ranges[idx][0] if idx < len(ranges) else pos
        out.append(bucket)
    return out


@lru_cache(maxsize=64)
def _shard_layout(path_str, size, mtime_ns):
    """Cached safetensors tensor offsets for access-order MoE shard warming."""
    spans = _tensor_ranges(path_str, size)
    if not spans:
        return None
    gate_w = down_w = None
    gate_aux = []
    down_aux = []
    post_spans = []
    for key, (a, b) in spans.items():
        if key.endswith((".W_gate_up.weight", ".W_gate_up")):
            gate_w = (a, b)
        elif key.endswith((".W_down.weight", ".W_down")):
            down_w = (a, b)
        elif ".W_gate_up." in key and not key.endswith((".comfy_quant", ".weight_codebook", ".weight_scale_2", ".weight_lut3", ".weight_lut5")):
            gate_aux.append((a, b))
        elif ".W_down." in key and not key.endswith((".comfy_quant", ".weight_codebook", ".weight_scale_2", ".weight_lut3", ".weight_lut5")):
            down_aux.append((a, b))
        elif ".mlp.merge_linear" in key or ".mlp.shared_" in key or ".mlp.modality_" in key:
            post_spans.append((a, b))
    if gate_w is None or down_w is None:
        return None
    return gate_w, down_w, tuple(sorted(gate_aux)), tuple(sorted(down_aux)), tuple(_merge_ranges(post_spans))


def _order_shard_ranges(path, ranges, chunk_bytes):
    """Order uncached MoE shard ranges to match run_layer's paired expert access.

    MAGI-2 safetensors shards store W_down and W_gate_up as separate multi-GiB
    tensors, while BankReader consumes matching expert slices from both in
    lockstep. Interleaving synchronized stripes of W_gate_up, W_down and their
    scales ensures that even a partially warmed shard serves both banks hot from
    expert 0 onward instead of stalling on cold mmap faults in the second bank.
    """
    if not ranges:
        return []
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return list(ranges)
    layout = _shard_layout(str(path), st.st_size, st.st_mtime_ns)
    if layout is None:
        return list(ranges)
    gate_w, down_w, gate_aux, down_aux, post_mask = layout
    sorted_ranges = _merge_ranges(ranges)
    gate_r = _intersect_ranges(sorted_ranges, [gate_w])
    down_r = _intersect_ranges(sorted_ranges, [down_w])
    min_bank = max(1, 2 * int(chunk_bytes))
    if (sum(b - a for a, b in gate_r) < min_bank
            or sum(b - a for a, b in down_r) < min_bank):
        return list(ranges)
    banks = [gate_r, down_r]
    for aux in (*gate_aux, *down_aux):
        aux_r = _intersect_ranges(sorted_ranges, [aux])
        if sum(b - a for a, b in aux_r) >= int(chunk_bytes):
            banks.append(aux_r)
    bank_mask = _merge_ranges([span for bank in banks for span in bank])
    other = _subtract_ranges(sorted_ranges, bank_mask)
    post_ranges = _intersect_ranges(other, post_mask)
    pre_ranges = _subtract_ranges(other, post_mask)

    bank_total = sum(b - a for bank in banks for a, b in bank)
    stripe_bytes = max(1, 32 * int(chunk_bytes))
    stripes = max(1, min(64, bank_total // stripe_bytes))
    if stripes < 2:
        return pre_ranges + [span for bank in banks for span in bank] + post_ranges

    bank_parts = [_partition_ranges(bank, stripes) for bank in banks]
    ordered = list(pre_ranges)
    for s in range(stripes):
        for parts in bank_parts:
            ordered.extend(parts[s])
    ordered.extend(post_ranges)
    return ordered


def _split_ranges(ranges, parts, limit):
    """Truncate merged byte ranges to limit bytes and partition evenly across parts."""
    clipped, _ = _slice_ranges(ranges, limit)
    total = sum(b - a for a, b in clipped)
    if total <= 0:
        return []
    if parts <= 1 or total < 2 * _WARM_CHUNK_BYTES:
        return [clipped]
    return [bucket for bucket in _partition_ranges(clipped, parts) if bucket]


@dataclass
class _ActiveWarm:
    path: Path
    cancel: threading.Event
    futures: list
    remaining: int
    hold_queued: bool = False


class ShardWarmer:
    """Read ahead into the OS page cache using one reusable buffer per worker."""
    def __init__(self, enabled, *, workers=2, chunk_bytes=_WARM_CHUNK_BYTES,
                 reserve_bytes=_WARM_RESERVE_BYTES, min_bytes=_MIN_WARM_BYTES,
                 available_fn=_readahead_capacity):
        self.enabled = bool(enabled)
        self.workers = max(1, int(workers))
        self.chunk_bytes = int(chunk_bytes)
        self.reserve_bytes = int(reserve_bytes)
        if windows_readahead_workers() and reserve_bytes == _WARM_RESERVE_BYTES:
            # The Windows file cache has no fadvise(DONTNEED) equivalent here.
            self.reserve_bytes = 8 * _GIB
        self.min_bytes = int(min_bytes)
        self._available_fn = available_fn
        self._pool = None
        self._evict_pool = None
        self._lock = threading.Lock()
        self._local = threading.local()
        self._closed = False
        self._active = None    # _ActiveWarm
        self._queued = None    # (path, ranges, current_bytes)
        self._deferred = None  # (path, ordered_ranges, warmed_bytes, ready)
        self._current_path = None
        self._current_rem = 0

    def __enter__(self):
        if self.enabled:
            self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="magi-warm")
            self._evict_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-evict")
        return self

    def __exit__(self, *exc):
        with self._lock:
            self._closed = True
            self._queued = None
            self._deferred = None
            active = self._active
        if active is not None:
            active.cancel.set()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._evict_pool is not None:
            self._evict_pool.shutdown(wait=True, cancel_futures=False)
            self._evict_pool = None
        with self._lock:
            self._active = None
        self._local = threading.local()

    def _read_worker(self, active, blocks, cursor, job_lock):
        buf = getattr(self._local, "buf", None)
        if buf is None or len(buf) != self.chunk_bytes:
            buf = memoryview(bytearray(self.chunk_bytes))
            self._local.buf = buf
        fadvise = getattr(os, "posix_fadvise", None)
        willneed = getattr(os, "POSIX_FADV_WILLNEED", None)
        sequential = getattr(os, "POSIX_FADV_SEQUENTIAL", None)
        lookahead = _WARM_LOOKAHEAD_CHUNKS * self.chunk_bytes
        try:
            with open(active.path, "rb", buffering=0) as f:
                fd = f.fileno()
                if fadvise is not None and sequential is not None:
                    try:
                        fadvise(fd, 0, 0, sequential)
                    except OSError:
                        pass
                can_advise = fadvise is not None and willneed is not None
                file_pos = 0
                while not active.cancel.is_set():
                    with job_lock:
                        idx = cursor[0]
                        if idx >= len(blocks):
                            break
                        cursor[0] = idx + 1
                    for a, b in blocks[idx]:
                        if active.cancel.is_set():
                            break
                        if a != file_pos:
                            f.seek(a)
                            file_pos = a
                        pos = a
                        advise_end = a
                        while pos < b and not active.cancel.is_set():
                            if can_advise:
                                target = min(b, pos + lookahead)
                                if target > advise_end:
                                    try:
                                        fadvise(fd, advise_end, target - advise_end, willneed)
                                    except OSError:
                                        can_advise = False
                                    advise_end = target
                            take = min(self.chunk_bytes, b - pos)
                            n = f.readinto(buf[:take])
                            if not n:
                                break
                            pos += n
                            file_pos += n
        except OSError:
            pass
        finally:
            with self._lock:
                active.remaining -= 1
                if active.remaining == 0:
                    if self._active is active:
                        self._active = None
                    if not self._closed and not active.hold_queued:
                        if self._deferred is not None and self._deferred[3]:
                            dpath, dranges, dwarmed, _ = self._deferred
                            self._deferred = None
                            self._submit_locked(dpath, dranges, 0, ordered=True, prior_warmed=dwarmed)
                        elif self._queued is not None:
                            queued = self._queued
                            self._queued = None
                            self._submit_locked(*queued)

    def _submit_locked(self, path, ranges, current_bytes, *, ordered=False, prior_warmed=0):
        if self._pool is None or self._closed or not ranges:
            return
        total = sum(b - a for a, b in ranges)
        if total < self.min_bytes:
            return
        try:
            avail = self._available_fn()
        except Exception:
            return
        ordered_ranges = list(ranges) if ordered else _order_shard_ranges(path, ranges, self.chunk_bytes)
        budget = avail - current_bytes - prior_warmed - self.reserve_bytes
        if budget < self.min_bytes:
            # On modest RAM, remember this shard so it can warm immediately once
            # progressive eviction or finish_layer frees current_bytes.
            if current_bytes > 0:
                self._deferred = (path, ordered_ranges, prior_warmed, False)
            return
        if budget < total:
            taken, remainder = _slice_ranges(ordered_ranges, budget)
            taken_bytes = sum(b - a for a, b in taken)
            if taken_bytes < self.min_bytes:
                if current_bytes > 0:
                    self._deferred = (path, ordered_ranges, prior_warmed, False)
                return
            rem_bytes = sum(b - a for a, b in remainder)
            if current_bytes > 0 and rem_bytes >= self.min_bytes:
                self._deferred = (path, remainder, prior_warmed + taken_bytes, False)
            elif self._deferred is not None and self._deferred[0] == path:
                self._deferred = None
            work_ranges, work_limit = taken, taken_bytes
        else:
            if self._deferred is not None and self._deferred[0] == path:
                self._deferred = None
            work_ranges, work_limit = ordered_ranges, total
        block_bytes = max(1, 8 * self.chunk_bytes)
        num_blocks = max(self.workers, (work_limit + block_bytes - 1) // block_bytes)
        blocks = _split_ranges(work_ranges, num_blocks, work_limit)
        if not blocks:
            return
        num_workers = min(self.workers, len(blocks))
        active = _ActiveWarm(path=path, cancel=threading.Event(), futures=[], remaining=num_workers)
        cursor = [0]
        job_lock = threading.Lock()
        self._active = active
        active.futures = [
            self._pool.submit(self._read_worker, active, blocks, cursor, job_lock)
            for _ in range(num_workers)
        ]

    def schedule(self, path, ranges, current_bytes=0):
        """Start warming path now, or queue it immediately behind the active warm."""
        if not self.enabled or self._pool is None or not ranges:
            return
        path = Path(path)
        with self._lock:
            if self._closed:
                return
            if self._active is None:
                if self._deferred is not None and self._deferred[0] != path:
                    self._deferred = None
                self._submit_locked(path, ranges, current_bytes)
            elif self._active.path != path:
                self._queued = (path, ranges, current_bytes)

    def set_current(self, path, current_bytes):
        """Record the active layer shard's uncached resident byte budget for progressive eviction."""
        path = Path(path)
        with self._lock:
            self._current_path = path
            self._current_rem = max(0, int(current_bytes))

    def _evict_ranges_and_wake(self, path, ranges, nbytes):
        evict_ranges(path, ranges)
        with self._lock:
            if self._closed:
                return
            if self._current_path == path:
                self._current_rem = max(0, self._current_rem - nbytes)
                cur_rem = self._current_rem
            else:
                return
            if self._deferred is not None and self._deferred[0] != path and self._active is None:
                dpath, dranges, dwarmed, _ = self._deferred
                rem_total = sum(b - a for a, b in dranges)
                try:
                    avail = self._available_fn()
                except Exception:
                    return
                budget = avail - cur_rem - dwarmed - self.reserve_bytes
                # Resume deferred warming once enough current-shard pages have been
                # dropped to warm a meaningful chunk (or the full remainder).
                if budget >= min(rem_total, max(self.min_bytes, _PROGRESSIVE_EVICT_BYTES)):
                    self._deferred = None
                    self._submit_locked(dpath, dranges, cur_rem, ordered=True, prior_warmed=dwarmed)

    def evict_consumed(self, path, ranges, nbytes):
        """Asynchronously evict already-staged byte ranges of path and wake deferred warming."""
        if not self.enabled or not ranges or nbytes <= 0:
            return
        path = Path(path)
        with self._lock:
            if self._closed or self._evict_pool is None:
                return
            pool = self._evict_pool
        pool.submit(self._evict_ranges_and_wake, path, tuple(ranges), int(nbytes))

    def finish_layer(self, path, *, evict=False):
        """Stop any still-running warm of path, then optionally evict its clean pages."""
        path = Path(path)
        to_wait = None
        held = False
        with self._lock:
            if self._current_path == path:
                self._current_path = None
                self._current_rem = 0
            if self._active is not None and self._active.path == path:
                self._active.cancel.set()
                if evict:
                    self._active.hold_queued = True
                    held = True
                to_wait = list(self._active.futures)
            if self._queued is not None and self._queued[0] == path:
                self._queued = None
            if self._deferred is not None and self._deferred[0] == path:
                self._deferred = None
        if to_wait is not None:
            for fut in to_wait:
                fut.result()
        if evict:
            with self._lock:
                needs_sync = (
                    held
                    or self._evict_pool is None
                    or self._closed
                    or (self._deferred is not None and self._deferred[0] != path)
                )
            if not needs_sync:
                self._evict_pool.submit(evict_file, path)
                return
            evict_file(path)
            with self._lock:
                if self._closed:
                    return
                if self._deferred is not None and self._deferred[0] != path:
                    dpath, dranges, dwarmed, _ = self._deferred
                    if self._active is None:
                        self._deferred = None
                        self._submit_locked(dpath, dranges, 0, ordered=True, prior_warmed=dwarmed)
                    else:
                        self._deferred = (dpath, dranges, dwarmed, True)
                elif held and self._active is None and self._queued is not None:
                    qpath, qranges, _ = self._queued
                    self._queued = None
                    self._submit_locked(qpath, qranges, 0)


class PinnedStaging:
    """Two-slot reusable pinned host slab for BankReader H2D copies.

    Avoids per-span cudaHostAlloc/free churn while keeping pinned RAM bounded
    to two expert batches across the entire sampling run. Uses bounded C
    pread/memcpy workers to bypass Linux mmap page-fault/munmap overhead and
    avoid PyTorch OpenMP thread oversubscription inside CPU-quota containers.
    """
    def __init__(self, io_profile="system", *, ram_policy="standard"):
        self.io_profile = io_profile
        self.last_scan = False
        rotating = "1" if ram_policy == "rotating_rows" else "0"
        self.overlapped_batches = 0
        self.overlapped_retries = 0
        self.pread_retries = 0
        self.unmapped_layers = 0
        self.direct_bytes = 0
        self.skipped_bytes = 0
        self.read_seconds = 0.
        self.slow_batches = 0
        self.slow_seconds = 0.
        self._slow_run = 0
        self._slow_run_seconds = 0.
        self._slow_run_bytes = 0
        self._last_slow_notice = 0.
        self._warned_read = False
        self.read_limit_gbps = 0.
        self.pace_seconds = self._next_read = 0.
        self.primary_budget = None
        if io_profile == "windows_nvme":
            from .t8_sustained import configured
            self.primary_budget = configured()
            try:
                rate = float(os.environ.get("MAGI2_T8_MAX_GBPS", "0"))
                if .25 <= rate <= 64.:
                    self.read_limit_gbps = rate
            except ValueError:
                pass
        self.packed_bytes = self.packed_raw_bytes = self.packed_batches = 0
        self.stripe_bytes = 0
        self.primary_seconds = self.stripe_seconds = 0.
        self.row_fill_bytes = self.row_hit_bytes = 0
        self.device_fill_bytes = self.device_hit_bytes = 0
        self.row_overlap = 0
        self.replaced_rows = 0
        self.pending_fills = None
        self.deferred_fills = 0
        if io_profile == "windows_nvme" and os.getenv("MAGI2_T8_ASYNC_FILL", rotating) == "1":
            from .t8_hot_rows import FillQueue
            self.pending_fills = FillQueue()
        self._overlap_hits = os.getenv("MAGI2_T8_OVERLAP_ROWS","1") == "1"
        self._stripe_pool = None
        self.primed_batches = 0
        self.h2d_bytes = self.h2d_omitted = self.h2d_partial = 0
        copy_mode = os.getenv("MAGI2_T8_COPY_ACTIVE","0")
        self._partial_h2d = io_profile == "windows_nvme" and copy_mode in ("1", "batch")
        self._batch_h2d = self._partial_h2d and copy_mode == "batch"
        self.h2d_grouped = 0
        self.prepared = None
        self.shards = None
        if io_profile == "windows_nvme" and os.getenv("MAGI2_T8_LAYER_CACHE",rotating) == "1":
            from .t8_layer_cache import Layers
            self.prepared = Layers()
        self._slabs = [None, None]
        self._events = [None, None]
        self._next = 0
        self._pageable = False
        self._pool = None
        self._copy_pool = None
        self._copy_workers = _staging_copy_workers()

    def pace_read(self, nbytes, started, secondary=0):
        """Optional pacing on the sole staging thread. No unused credit after idle.

        Limit staged windows only. Never include the explicit wait in observed
        device service time, or wait on a batch already slower than the cap.
        """
        if (not self.read_limit_gbps and self.primary_budget is None) or nbytes <= 0:
            return
        until = started
        if self.read_limit_gbps:
            self._next_read = max(started,self._next_read) + nbytes / (self.read_limit_gbps*1e9)
            until = self._next_read
        if self.primary_budget is not None:
            until = max(until, self.primary_budget.reserve(nbytes-secondary, started))
        now = time.perf_counter()
        delay = until - now
        if delay >= .002:
            time.sleep(delay)
            self.pace_seconds += time.perf_counter() - now

    def account_read(self, nbytes, elapsed, secondary=0, lane_times=None):
        """Track only complete staged reads, excluding CUDA transfer and compute."""
        self.direct_bytes += nbytes
        self.read_seconds += elapsed
        self.stripe_bytes += secondary
        main_time, side_time = lane_times if secondary and lane_times else (elapsed, 0.)
        self.primary_seconds += main_time
        self.stripe_seconds += side_time
        # A replica-only hit can exceed 4 GB/s during a long stall on the
        # primary drive. It tells us nothing about recovery on that drive.
        main_size = nbytes - secondary
        main_slow = main_size >= 8 * 1024**2 and main_time > max(.10, main_size/350e6)
        if main_slow or (nbytes >= 8 * 1024**2 and elapsed > max(.10, nbytes/350e6)):
            self.slow_batches += 1
            self.slow_seconds += elapsed
            self._slow_run += 1
            self._slow_run_seconds += elapsed
            self._slow_run_bytes += nbytes
            if self._slow_run == 3 and not self._warned_read:
                self._warned_read = True
                self._last_slow_notice = self.slow_seconds
                logging.getLogger(__name__).warning(
                    "T8 MAGI-2 连续 3 批权重读取缓慢，上一批 %.1f MB/s。"
                    "请查看采样报告 staged_reads 和模型盘的读速，当前仍在加载权重。",
                    nbytes/elapsed/1e6,
                )
            elif self._slow_run >= 3 and self.slow_seconds - self._last_slow_notice >= 60.:
                self._last_slow_notice = self.slow_seconds
                logging.getLogger(__name__).info(
                    "T8 MAGI-2 仍在加载权重，本段低速读取 %.2f GB，用时 %.1f 秒，平均 %.1f MB/s。",
                    self._slow_run_bytes/1e9, self._slow_run_seconds,
                    self._slow_run_bytes/self._slow_run_seconds/1e6,
                )
        elif main_size >= 8 * 1024**2:
            if self._slow_run >= 3 and self._slow_run_seconds >= 10.:
                logging.getLogger(__name__).info(
                    "T8 MAGI-2 上一批主盘读速 %.1f MB/s，此前连续低速读取 %.1f 秒。",
                    main_size/max(main_time, 1.e-9)/1e6, self._slow_run_seconds,
                )
            self._slow_run = 0
            self._slow_run_seconds = 0.
            self._slow_run_bytes = 0

    def _get_pool(self):
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-read")
        return self._pool

    def _get_copy_pool(self):
        if self._copy_workers > 1 and self._copy_pool is None:
            self._copy_pool = ThreadPoolExecutor(
                max_workers=self._copy_workers, thread_name_prefix="magi-copy"
            )
        return self._copy_pool

    def _clear_buffers(self):
        if self.pending_fills is not None:
            self.pending_fills.drain()
        for ev in self._events:
            if ev is not None:
                ev.synchronize()
        self._slabs = [None, None]
        self._events = [None, None]

    def stage_to(self, groups, device, stream, *, file_specs=None, fds=None, active=None, rows=None):
        slot = self._next & 1
        self._next += 1
        if self.pending_fills is not None:
            self.pending_fills.fence(slot, rows)
        prev = self._events[slot]
        if prev is not None:
            prev.synchronize()
            self._events[slot] = None
        uncached = bool(fds and any(isinstance(f, WindowsShard) and f.uncached for f in fds.values()))
        total = 0
        for group in groups:
            for t in group:
                if t.device.type == "cpu" and t.nbytes:
                    if uncached:
                        total = ((total + 4095) & ~4095) + 4096 + t.nbytes
                    else:
                        total = ((total + 255) & ~255) + t.nbytes
        if uncached:
            total = (total + 4095) & ~4095
        slab = self._slabs[slot]
        if total and not self._pageable and (
                slab is None or slab.numel() < total or (uncached and slab.data_ptr() & 4095)):
            try:
                slab = torch.empty(total + (4096 if uncached else 0), dtype=torch.uint8,
                                   device='cpu', pin_memory=True)
                if uncached:
                    shift = (-slab.data_ptr()) & 4095
                    slab = slab[shift:shift + total]
                    # Holes without tokens are deliberately left unchanged
                    # by a gather read. Initialize each slab once.
                    slab.zero_()
                self._slabs[slot] = slab
            except (RuntimeError, MemoryError) as error:
                self._clear_buffers()
                self._pageable = True
                logging.getLogger(__name__).warning(
                    "MAGI-2 could not pin the transfer buffer. Using pageable copies: %s", error)
        if self._pageable:
            with torch.cuda.device(device), torch.cuda.stream(stream):
                out = tuple([t.to(device, non_blocking=False) for t in group] for group in groups)
                return out, stream.record_event()
        slab_ptr = slab.data_ptr() if slab is not None else 0
        copy_pool = self._get_copy_pool() if (_LIBC_PREAD is not None or _LIBC_MEMCPY is not None) else None
        nw = self._copy_workers
        offset = 0
        plan = []
        futs = []
        overlapped = {}
        fallback_copies = []
        for gi, group in enumerate(groups):
            gspecs = file_specs[gi] if (file_specs is not None and file_specs[gi] is not None) else None
            gplan = []
            for ti, t in enumerate(group):
                if t.device.type == "cpu" and t.nbytes:
                    offset = ((offset + 4095) & ~4095) if uncached else ((offset + 255) & ~255)
                    nb = t.nbytes
                    spec = gspecs[ti] if gspecs is not None else None
                    fd = fds.get(spec[0]) if (spec is not None and fds is not None) else None
                    direct = (not fd.failed if isinstance(fd, WindowsShard)
                              else fd is not None and _LIBC_PREAD is not None)
                    direct = direct and spec[2] == nb
                    read_start, read_size = offset, nb
                    if direct:
                        file_off = spec[1]
                        if isinstance(fd, WindowsShard) and fd.uncached:
                            window = sector_window(offset, nb, file_off, fd.size)
                            if window is None or file_off % t.element_size():
                                direct = False
                            else:
                                offset, read_start, file_off, read_size = window
                    if direct and isinstance(fd, WindowsShard) and fd.overlapped:
                        # Keep gate/up, down and scales together. The staging
                        # worker submits bounded requests to their shared file.
                        overlapped.setdefault(fd, []).append((read_start, read_size, file_off, offset, t))
                    elif direct and rows and t.ndim == 3 and isinstance(fd, int):
                        from .t8_fitq_linux import read_rows
                        try:
                            if not read_rows(self, slab, offset, t, fd, file_off, rows, active, copy_pool):
                                # Uncached heads still use the parallel POSIX reader.
                                from .t8_fitq_linux import _fetch
                                started = time.perf_counter()
                                _fetch(_read_staged_file, fd, slab, [(offset, nb, file_off)],
                                       copy_pool, nw, _PARALLEL_COPY_MIN_BYTES)
                                self.account_read(nb, time.perf_counter() - started)
                                self.pace_read(nb, started)
                        except OSError:
                            self.pread_retries += 1
                            fallback_copies.append((offset, t))
                    elif direct:
                        if copy_pool is not None and read_size >= _PARALLEL_COPY_MIN_BYTES:
                            ch = ((read_size + nw - 1) // nw + 4095) & ~4095
                            o = 0
                            while o < read_size:
                                sz = min(ch, read_size - o)
                                futs.append((
                                    copy_pool.submit(_read_staged_file, fd, slab, read_start + o, sz, file_off + o),
                                    offset, t,
                                ))
                                o += sz
                        else:
                            try:
                                _read_staged_file(fd, slab, read_start, read_size, file_off)
                            except OSError:
                                fallback_copies.append((offset, t))
                    elif _LIBC_MEMCPY is not None and t.is_contiguous():
                        src_ptr = t.data_ptr()
                        if copy_pool is not None and nb >= _PARALLEL_COPY_MIN_BYTES:
                            ch = ((nb + nw - 1) // nw + 4095) & ~4095
                            o = 0
                            while o < nb:
                                sz = min(ch, nb - o)
                                futs.append((
                                    copy_pool.submit(_LIBC_MEMCPY, slab_ptr + offset + o, src_ptr + o, sz),
                                    offset, t,
                                ))
                                o += sz
                        else:
                            _LIBC_MEMCPY(slab_ptr + offset, src_ptr, nb)
                    else:
                        fallback_copies.append((offset, t))
                    gplan.append((True, offset, nb, t.dtype, t.shape, None))
                    offset += nb
                else:
                    gplan.append((False, 0, 0, None, None, t))
            plan.append(gplan)
        fill_pool = self._get_copy_pool() if rows and self.pending_fills is not None else None
        deferred = []
        device_rows = []
        for fd, items in overlapped.items():
            try:
                view = memoryview(slab.numpy())
                windows = []
                transfers = []
                routed = 0
                for start, nb, off, pos, t in items:
                    if (active or rows) and t.ndim == 3 and (not active or len(t) == active[0]):
                        from .t8_gather import read_windows
                        pieces = read_windows(start, nb, off, pos, t.nbytes, active)
                        routed += sum(n for _,n,_ in pieces)
                        if rows:
                            bank, first = rows
                            pending = bank.plan(fd._identity, off+pos-start, first,len(t),t.nbytes//len(t),active)
                            if pending is not None:
                                transfers.append((pending,pos,t.nbytes))
                                pieces = ([] if pending.missing is False else read_windows(
                                    start,nb,off,pos,t.nbytes,pending.missing))
                        windows.extend(pieces)
                    else:
                        windows.append((start, nb, off))
                        routed += nb
                stripe = getattr(fd, "_stripe", None)
                concurrent = nullcontext(False)
                if transfers and self._overlap_hits:
                    from .t8_hot_rows import overlap
                    concurrent = overlap(self._get_copy_pool(),view,transfers,windows)
                with concurrent as copied_middle:
                    t0 = time.perf_counter()
                    secondary = 0
                    if stripe is None:
                        fd.read_many(view, windows)
                    else:
                        if self._stripe_pool is None:
                            self._stripe_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-ssd")
                        secondary = stripe.read(fd, view, windows, self._stripe_pool)
                    actual = sum(nb for _, nb, _ in windows)
                    self.account_read(actual, time.perf_counter()-t0, secondary,
                                      getattr(stripe, "service_times", None))
                self.row_overlap += int(copied_middle)
                self.pace_read(actual,t0,secondary)
                self.skipped_bytes += sum(item[1] for item in items) - routed
                for job,pos,size in transfers:
                    fills,hits = job.complete(view[pos:pos+size],middle=copied_middle,
                                              defer=fill_pool is not None,pool=copy_pool,workers=nw)
                    if fills and fill_pool is not None:
                        deferred.append((job,view[pos:pos+size]))
                    self.row_fill_bytes += fills
                    self.row_hit_bytes += hits
                for job,pos,size in transfers:
                    if job.device_hit or job.device_new:
                        device_rows.append((job,pos,size))
                if fd.overlapped:
                    self.overlapped_batches += 1
                else:
                    self.overlapped_retries += 1
            except (OSError, RuntimeError, TypeError, BufferError):
                self.overlapped_retries += 1
                # The reader has retired all outstanding writes. Restore
                # every tensor in this batch, including any partial reads.
                fallback_copies.extend((offset, t) for _, _, _, offset, t in items)
        if futs:
            failed_offsets = set()
            for fut, off, t in futs:
                try:
                    fut.result()
                except OSError:
                    if off not in failed_offsets:
                        failed_offsets.add(off)
                        fallback_copies.append((off, t))
        for off, t in fallback_copies:
            dst = slab[off:off + t.nbytes].view(t.dtype).view(t.shape)
            if isinstance(t, FileRows):
                t.load(dst)
            else:
                dst.copy_(t)
        # No fallback or disk writer may still be modifying this slot.
        for job,src in deferred:
            self.pending_fills.submit(fill_pool,slot,job,src)
            self.deferred_fills += 1
        with torch.cuda.device(device), torch.cuda.stream(stream):
            starts = [p[1] for g in plan for p in g if p[0]] if uncached else []
            # Safetensors headers often begin at byte 8 mod 16. Rebase the
            # transfer to align both expert banks when all offsets agree.
            shift = starts[0] if starts and all((x-starts[0]) % 16 == 0 for x in starts) else 0
            regions = None
            if self._partial_h2d and active and offset and uncached:
                from .t8_gather import transfer_runs
                regions = transfer_runs(plan,active,shift,offset)
            if regions:
                # A direct transfer per occupied run saves PCIe bandwidth.
                # Zeroing the holes also keeps any unpack fallback well-defined.
                gpu_slab = torch.zeros(offset-shift,dtype=torch.uint8,device=device)
                sent = False
                if self._batch_h2d:
                    from .t8_dma import batch
                    try:
                        sent = batch(gpu_slab,slab,regions,shift,stream)
                    except BaseException:
                        # Native copies are outside torch's pinned allocator.
                        # Retire even a partially submitted transfer on error.
                        stream.synchronize()
                        raise
                    if sent:
                        self._events[slot] = stream.record_event()
                        self.h2d_grouped += 1
                if not sent:
                    for begin,end in regions:
                        gpu_slab[begin-shift:end-shift].copy_(slab[begin:end],non_blocking=True)
                copied = sum(end-begin for begin,end in regions)
                self.h2d_bytes += copied
                self.h2d_omitted += offset-shift-copied
                self.h2d_partial += 1
            else:
                gpu_slab = slab[shift:offset].to(device, non_blocking=True) if offset else None
                self.h2d_bytes += offset-shift
            for job,pos,size in device_rows:
                # Restore resident rows after H2D overwrote the slab and before
                # the compute stream's completion event. Aligned disk reads
                # may have overlaid partial endpoint pages.
                region = gpu_slab[pos-shift:pos-shift+size]
                fills,hits = job.rows.device_rows.update(region,stream,job.first,job.stride,
                                                         job.device_new,job.device_hit)
                self.device_fill_bytes += fills
                self.device_hit_bytes += hits
            out = tuple(
                [
                    gpu_slab[off-shift:off-shift + nb].view(dtype).view(shape) if staged
                    else t.to(device, non_blocking=False)
                    for staged, off, nb, dtype, shape, t in gplan
                ]
                for gplan in plan
            )
            ready = stream.record_event()
        self._events[slot] = ready
        return out, ready

    def clear(self):
        if getattr(self, "_t8_mixed_peer", None) is not None:
            from .t8_bank_io import release
            release(self)
        if getattr(self, "shards", None):
            self.shards.close()
            self.shards = None
        if self.prepared is not None:
            self.prepared.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._copy_pool is not None:
            self._copy_pool.shutdown(wait=True, cancel_futures=True)
            self._copy_pool = None
        if self._stripe_pool is not None:
            self._stripe_pool.shutdown(wait=True, cancel_futures=True)
            self._stripe_pool = None
        self._clear_buffers()


class BankReader:
    """Pipeline file reads, host-to-device transfer and expert execution.

    One producer owns the copy stream and both pinned slots. The T8 queue
    allows two future batches to be staged while the consumer is busy.
    MAGI2_T8_QUEUE_DEPTH=1 restores the original one-batch lookahead.
    """
    def __init__(self, gate, down, device, prefetch, staging=None, *, on_consumed=None):
        self.gate, self.down = gate, down
        self.device = torch.device(device)
        self._on_device = all(t.device == self.device for t in (*gate.parts, *down.parts))
        self.stream = _copy_stream(self.device) if (
            prefetch and self.device.type == "cuda") else None
        self._staging = staging
        self._owns_staging = False
        self.pool = None
        self._depth = 1 if os.environ.get("MAGI2_T8_QUEUE_DEPTH", "").strip() == "1" else 2
        self._pending = None
        self._lookahead = None
        self._fds = {}
        self._routes = {}
        self._rows = None
        self._packed = None
        self._codec_error = self._last_codec = None
        self._ram_banks = any(getattr(b,"packed_cpu",None) is not None for b in (gate,down))
        self._on_consumed = on_consumed
        self._evict_pending = {}  # path_str -> [list_of_(a,b), total_bytes]

    def __enter__(self):
        if self.stream is not None and not self._on_device:
            if self._staging is None:
                self._staging = PinnedStaging()
                self._owns_staging = True
            self.pool = self._staging._get_pool()
            if _LIBC_PREAD is not None or windows_readinto():
                profile = getattr(self._staging, "io_profile", "system")
                for bank in (self.gate, self.down):
                    for spec in (getattr(bank, "_file_parts", None) or ()):
                        if spec is not None and spec[0] not in self._fds:
                            try:
                                stat = getattr(bank, "_source_stat", None)
                                if stat is not None and (_LIBC_PREAD is None or windows_overlapped(profile)):
                                    self._fds[spec[0]] = WindowsShard(spec[0], stat, profile)
                                elif _LIBC_PREAD is not None:
                                    self._fds[spec[0]] = os.open(spec[0], os.O_RDONLY)
                            except OSError:
                                pass
        if self.pool and self._fds and os.getenv("MAGI2_T8_PACK_DIR"):
            from .t8_pack import open_for
            try:
                self._packed = open_for(self)
            except BaseException:
                self.__exit__(*sys.exc_info())
                raise
        from .t8_volumes import reader_sources
        folder, mirror = reader_sources(self._staging, self.gate)
        if folder and self._packed is None:
            from .t8_stripe import attach
            for fd in self._fds.values():
                if isinstance(fd, WindowsShard):
                    attach(fd, folder)
        elif self._packed is None and self.pool and self.gate.fmt == "fitq2":
            # A hybrid can read the native or the FITQ bank per layer.
            if mirror:
                from . import t8_mirror
                try:
                    t8_mirror.attach(self._staging, self._fds.values(), mirror)
                except BaseException:
                    self.__exit__(*sys.exc_info())
                    raise
        return self

    def _drain_pending(self):
        # Cancel the tail before waiting on the head. No worker may still
        # access a source mapping when __exit__ closes the layer's handles.
        futures = self._lookahead, self._pending
        self._lookahead = self._pending = None
        for pending in futures:
            if pending is not None and not pending.cancel():
                try:
                    pending.result()
                except BaseException:
                    pass

    def _flush_consumed(self, force=False):
        if self._on_consumed is None or not self._evict_pending:
            return
        for path_str in list(self._evict_pending):
            ranges, total = self._evict_pending[path_str]
            if ranges and (force or total >= _PROGRESSIVE_EVICT_BYTES):
                merged = _merge_ranges(ranges)
                self._evict_pending[path_str] = ([], 0)
                self._on_consumed(path_str, merged, total)

    def __exit__(self, *exc):
        try:
            self._drain_pending()
            queue = getattr(self._staging,"pending_fills",None)
            if queue is not None:
                queue.drain()
            ring = getattr(getattr(self,"_rows",None),"rotation",None)
            if ring is not None:
                self._staging.replaced_rows += ring.finish(self._rows,cancel=bool(exc[0]))
            self._flush_consumed(force=True)
            if self._packed is not None:
                self._packed.close(not exc[0])
                self._packed = None
            if self._last_codec is not None:
                self._last_codec.synchronize()
                if not exc[0] and self._codec_error.item():
                    raise ValueError("Corrupt MAGI-2 RAM cache stream")
        finally:
            self._evict_pending.clear()
            self.pool = None
            for fd in self._fds.values():
                try:
                    if isinstance(fd, WindowsShard):
                        fd.close()
                    else:
                        os.close(fd)
                except OSError:
                    pass
            self._fds.clear()
            if self._owns_staging and self._staging is not None:
                self._staging.clear()
                self._staging = None

    def set_routes(self, schedule):
        """Register the routing result before submitting non-primed spans."""
        if (not self.pool or not self._fds or self._staging.io_profile != "windows_nvme"
                or self.gate.fmt != "convrot_w4a4" or self.down.fmt != self.gate.fmt
                or os.getenv("MAGI2_T8_GATHER", "1") == "0"):
            return
        from .t8_gather import runs
        trace_root = os.getenv("MAGI2_T8_TRACE_ROWS")
        if trace_root and self.gate._file_parts and self.gate._file_parts[0]:
            from .t8_row_lane import record
            record(trace_root,self.gate._file_parts[0][0],schedule)
        if getattr(self.gate,"row_owner",None) is not None:
            from .t8_hot_rows import attach
            # The replica is paid for separately. Use RAM for other experts.
            excluded = next((fd._stripe.rows for fd in self._fds.values()
                             if hasattr(getattr(fd, "_stripe", None), "rows")), ())
            priority = None
            if getattr(self.gate.row_owner,"rotate_rows",False):
                from .t8_routing import active
                rank = getattr(active(),"priority",None)
                if rank is not None:
                    priority = rank()
                elif not getattr(self._staging,'last_scan',False):
                    # Full routing has no approximation policy. Rank only
                    # physical RAM placement by the current token counts.
                    from .t8_hot_rows import frequencies
                    priority = frequencies(schedule)
            self._rows = attach(self.gate,self.down,schedule,_host_headroom,exclude=excluded,priority=priority)
        self._routes = {(lo, hi): runs(lengths) for _, lo, hi, lengths, _, _ in schedule
                        if hi - lo == len(lengths) and 0 in lengths}

    def _transfer(self, span):
        a, b = span
        pin = self.stream is not None and not self._on_device
        return tuple([t.to(self.device, non_blocking=pin) for t in bank.read(a, b, pin)]
                     for bank in (self.gate, self.down))

    @torch.inference_mode()
    def _stage(self, span):
        a, b = span
        groups = (self.gate.read(a, b, False), self.down.read(a, b, False))
        if self._packed is not None:
            result = self._packed.stage(self._staging, self.stream, groups, span, self._routes.get(span))
            if result is not None:
                return result
        if self._ram_banks:
            from .t8_ram import read_groups, decode_groups
            banks = (self.gate,self.down)
            specs = tuple(bank.read_file_specs(a,b) for bank in banks)
            inputs, specs = read_groups(banks, groups, specs, span)
            staged = self._staging.stage_to(inputs,self.device,self.stream,
                                            file_specs=specs,fds=self._fds,active=self._routes.get(span))
            return decode_groups(self,groups,staged)
        if self._fds:
            file_specs = (self.gate.read_file_specs(a, b), self.down.read_file_specs(a, b))
            res = self._staging.stage_to(groups, self.device, self.stream,
                                         file_specs=file_specs, fds=self._fds,
                                         active=self._routes.get(span),
                                         **({"rows":(self._rows,a)} if self._rows else {}))
            if self._on_consumed is not None:
                for specs in file_specs:
                    if not specs:
                        continue
                    for spec in specs:
                        if spec is not None and spec[2] >= 65536:
                            path_str, off, nb = spec
                            entry = self._evict_pending.get(path_str)
                            if entry is None:
                                self._evict_pending[path_str] = ([(off, off + nb)], nb)
                            else:
                                entry[0].append((off, off + nb))
                                self._evict_pending[path_str] = (entry[0], entry[1] + nb)
                self._flush_consumed(force=False)
            return res
        return self._staging.stage_to(groups, self.device, self.stream)

    def _submit(self, span):
        return self.pool.submit(self._stage, span)

    def batches(self, spans):
        if not spans:
            return
        if self.pool is None:
            for span in spans:
                yield self._transfer(span)
            return
        consumer = torch.cuda.current_stream(self.device)
        try:
            self._pending = self._submit(spans[0])
            if self._depth == 2 and len(spans) > 1:
                self._lookahead = self._submit(spans[1])
            for i in range(len(spans)):
                batch, ready = self._pending.result()
                self._pending, self._lookahead = self._lookahead, None
                if i + self._depth < len(spans):
                    if self._depth == 1:
                        self._pending = self._submit(spans[i+1])
                    else:
                        self._lookahead = self._submit(spans[i+2])
                consumer.wait_event(ready)
                for group in batch:
                    for t in group:
                        t.record_stream(consumer)
                yield batch
                del batch
        finally:
            self._drain_pending()
