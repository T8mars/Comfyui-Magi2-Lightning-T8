# SPDX-License-Identifier: Apache-2.0
"""Bounded native reader for 1.35 and 2.25 bpw MAGI-2 FITQ checkpoints.

The core stores signed rotations on a subset of linear projections and
ordinary FP32/BF16 elsewhere. A MoE file stores 16 separately keyed heads,
not one contiguous bank. Preserve the T8 global expert numbering while
translating every read to the corresponding head's local byte offset.
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

import torch

from . import t8_fitq_codec as codec
from .t8_unmap import FileRows
from .t8_ahead import AheadReader
from .weights import BankReader, Matrix, _tensor_offsets, _host_headroom
from .t8_hot_rows import Rows, choose, frequencies


def _metadata(handle, stem, shape):
    raw = handle.get_tensor(stem + "comfy_quant")
    if raw.dtype != torch.uint8 or raw.ndim != 1 or raw.numel() > 2048:
        raise ValueError(f"Invalid FITQ metadata tensor {stem}")
    meta = json.loads(raw.numpy().tobytes())
    if not isinstance(meta,dict):
        raise ValueError(f"Invalid FITQ metadata {stem}")
    code, unit, block = (meta.get(key) for key in ("code", "unit", "rot_in"))
    n, k = shape[-2:]
    bank = len(shape) == 3
    valid_codes = codec.BANK_CODES if bank else codec.CORE_CODES
    if (meta.get("format") != "fitq2" or meta.get("version") != "2.0"
            or code not in valid_codes or meta.get("rot_out") != 1
            or not isinstance(unit,(float,int)) or not math.isfinite(unit) or unit <= 0
            or type(block) is not int or block not in (512,1024) or k % block or n % 16):
        raise ValueError(f"Unsupported FITQ parameters for {stem}")
    if bank and (meta.get("kind") != "mhl_moe_bank" or meta.get("num_experts") != 256
                 or meta.get("in_features") != k or meta.get("out_features") != n):
        raise ValueError(f"Invalid FITQ bank layout for {stem}")
    return code, float(unit), block


def _checked(tensor, shape, dtype, key):
    if tuple(tensor.shape) != tuple(shape) or tensor.dtype != dtype or not tensor.is_contiguous():
        raise ValueError(f"Unexpected FITQ {key} tensor {tensor.shape} {tensor.dtype}")
    return tensor


def _read(handle, key, cache, source):
    if cache is None:
        return handle.get_tensor(key)
    return cache.get(handle, key, source=source)


class CoreMatrix:
    fmt = "fitq2"
    # The stock .rotated flag denotes ConvRot. Keep it off so a LoRA
    # always sees the original, untransformed projection input.
    rotated = False

    def __init__(self, handle, key, shape, cache, source, device):
        stem = key.removesuffix("weight")
        self.shape = shape
        n, k = shape
        self.code, self.unit, self.block = _metadata(handle, stem, shape)
        width = k // 16 * codec.CODES[self.code].words
        self.data = _checked(_read(handle, key, cache, source), (n//16, width), torch.int32, key)
        self.scales = _checked(handle.get_tensor(key+"_scale"), (n,), torch.float32, key).to(device,copy=True)
        self.sign = _checked(handle.get_tensor(key+"_sign_in"), (k//32,), torch.int32, key).to(device,copy=True)
        self.names,self.parts,self.auxiliary = (key,),(self.data,),(self.scales,self.sign)

    def materialize(self, start, end, device):
        if start % 16 or end % 16 or not 0 <= start < end <= self.shape[0]:
            raise ValueError("Expected aligned FITQ rows")
        words = self.data[start//16:end//16].to(device)
        scales = self.scales[start:end].to(device)
        return codec.unpack(words, scales, self.code, self.unit)

    def encode(self, x):
        return codec.rotate(x, self.sign, self.block)


class HeadBank:
    fmt = "fitq2"
    rotated = False

    def __init__(self, handle, key, shape, cache, source, device, release_map):
        prefix, sep, name = key.rpartition(".moe_mlp.")
        count, n, k = shape
        if not sep or count != 4096:
            raise ValueError(f"Invalid FITQ bank {key}")
        kind = {"W_gate_up": "w13", "W_down": "w2"}[name]
        self.shape = shape
        self.parts,self.names = [],[]
        self.row_owner = cache if getattr(cache, "fitq_row_bytes", 0) else None
        source = Path(source)
        stat = source.stat()
        offsets = _tensor_offsets(str(source), stat.st_size, stat.st_mtime_ns)
        specs, signs = [], []
        params = None
        for head in range(16):
            stem = f"{prefix}.heads.{head}.{kind}."
            layout = _metadata(handle, stem, shape)
            if params is not None and params != layout:
                raise ValueError(f"Inconsistent FITQ layout across heads at {stem}")
            params = layout
            width = k // 16 * codec.CODES[layout[0]].words
            sign = _checked(handle.get_tensor(stem+"sign_in"), (k//32,), torch.int32, stem)
            signs.append(sign)
            for suffix, dims, dtype in (("streams", (256,n//16,width), torch.int32),
                                        ("s_row", (256,n), torch.float32)):
                tensor_key = stem + suffix
                owner = None if self.row_owner and suffix == "streams" else cache
                t = None
                if release_map:
                    from .t8_win_maps import direct
                    t = direct(handle,tensor_key,source,owner,256)
                if t is None:
                    t = _checked(_read(handle,tensor_key,owner,source), dims, dtype, tensor_key)
                elif (tuple(t.shape)!=dims or t.dtype!=dtype or t.identity!=(
                        stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)):
                    raise ValueError(f"Invalid direct FITQ weight {tensor_key}")
                spec = None
                if (t.device.type == "cpu" and offsets and tensor_key in offsets
                        and (cache is None or tensor_key not in cache.tensors)):
                    a, b = offsets[tensor_key]
                    if b-a != t.nbytes:
                        raise ValueError(f"Wrong FITQ byte range for {tensor_key}")
                    spec = (str(source), a, t.nbytes // 256, False)
                    if release_map and not isinstance(t,FileRows):
                        t = FileRows.from_part(spec, stat, t)
                self.parts.append(t)
                self.names.append(tensor_key)
                specs.append(spec)
        self.code, self.unit, self.block = params
        self.signs = torch.stack(signs).to(device)
        self.auxiliary = (self.signs,)
        self._file_parts = tuple(specs) if any(specs) else None
        self._source_stat = stat

    @staticmethod
    def _span(begin, end):
        head, first = divmod(begin, 256)
        if not 0 <= begin < end <= 4096 or first + end - begin > 256:
            raise ValueError("FITQ reads must stay within a single routing head")
        return 2*head, first, first + end - begin

    def read_file_specs(self, begin, end):
        if self._file_parts is None:
            return None
        index, start, stop = self._span(begin, end)
        return [None if s is None else (s[0], s[1]+start*s[2], (stop-start)*s[2])
                for s in self._file_parts[index:index+2]]

    def read(self, begin, end, pin=False):
        index, start, stop = self._span(begin, end)
        parts = [v[start:stop] for v in self.parts[index:index+2]]
        if pin:
            return [v.pin_memory() if v.device.type == "cpu" else v for v in parts]
        return parts

    def decode(self, parts):
        from .t8_fitq_mm import note
        note("fitq_decode_calls")
        return codec.unpack(parts[0],parts[1],self.code,self.unit)

    def encode(self, x, h):
        return codec.rotate(x,self.signs[h],self.block)


class Reader(BankReader):
    def set_head_routes(self, head, width, counts):
        if self._rows is not None or not self._fds:
            return
        owner = self.gate.row_owner
        if width != 256 or len(counts) != width or not 0 <= head < 16:
            return
        if getattr(owner, "fitq_resident_policy", "") == "heads":
            # These are allocation hints. Only rows actually requested by the
            # router can be filled, and each plane is published independently.
            hints = [(h, h*width, (h+1)*width, [1]*width, 0, width) for h in range(16)]
        else:
            hints = [(head, head*width, (head+1)*width, counts, 0, sum(counts))]
        self.set_routes(hints)
        self._routes.clear()

    def set_routes(self, schedule):
        if (not self.pool or not self._fds or self._staging.io_profile not in ("windows_nvme", "linux_pread")
                or os.getenv("MAGI2_T8_GATHER","1") == "0"):
            return
        from .t8_gather import runs
        trace_root = os.getenv("MAGI2_T8_TRACE_ROWS")
        if trace_root and self.gate._file_parts:
            from .t8_row_lane import record
            record(trace_root,next(s[0] for s in self.gate._file_parts if s),schedule)
        if self.gate.row_owner is not None:
            excluded = next((fd._stripe.rows for fd in self._fds.values()
                             if hasattr(getattr(fd,"_stripe",None),"rows")), ())
            self._rows = attach_rows(self.gate,self.down,schedule,self._staging,exclude=excluded)
        end = getattr(self._rows,"resident_end",0)
        self._routes = {(a,b): runs(counts) for _,a,b,counts,_,_ in schedule
                        if b > end and b-a == len(counts) and 0 in counts}

    def batches(self, spans):
        # Use a broadcast view so both the disk coalescer and the kernel
        # splitter can slice the sign table without copying a single word.
        for (a,b), (gate,down) in zip(spans,super().batches(spans),strict=True):
            sign = self.down.signs[a//256]
            yield gate, [*down, sign.expand(b-a,-1)]


class PrefetchReader(Reader,AheadReader):
    """Run FITQ's sign and routing logic with the existing async transfer queue."""


class Layer:
    def __init__(self, core, path, device, bank=None, bank_path=None, release_map=False):
        self.core_keys = set(core.keys())
        self.path, self.device = path, device
        self.bank, self.bank_path = bank, bank_path
        self.release_map = release_map

    def matrix(self, handle, key, shape, cache):
        if key.removesuffix("weight")+"comfy_quant" in self.core_keys:
            return CoreMatrix(handle,key,shape,cache,self.path,self.device)
        from .t8_bf_store import matches_layer
        packed=matches_layer(cache,key,shape)
        if packed is not None:return packed
        return Matrix(handle,key,shape,cache,source=self.path)

    def experts(self, key, shape, cache):
        if self.bank is None:
            raise ValueError(f"No FITQ bank for {key}")
        return HeadBank(self.bank,key,shape,cache,self.bank_path,self.device,self.release_map)


class HeadRows(Rows):
    """Row cache for lexicographically serialized, non-contiguous heads."""
    def matches(self, payload, first, count, stride):
        head, offset = divmod(first,256)
        if not (0 <= head < 16 and 0 < count <= 256-offset and stride in self.offsets):
            return False
        return self.offsets[stride][head] + offset*stride == payload


def _geometry(bank):
    if not bank._file_parts:
        return None
    planes = bank._file_parts[::2]
    if len(planes) != 16 or not all(planes):
        return None
    path, _, width, _ = planes[0]
    if not all(s[0] == path and s[2] == width and not s[3] for s in planes):
        return None
    return path,width,tuple(s[1] for s in planes)


def attach_rows(gate, down, schedule, staging, *, exclude=()):
    owner = gate.row_owner
    if owner is None or owner is not down.row_owner:
        return
    left,right = _geometry(gate),_geometry(down)
    if not left or not right or left[0] != right[0] or left[1] == right[1]:
        return
    key = left[0]
    st = gate._source_stat
    identity = (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
    strides = (left[1],right[1])
    seen = owner.row_layers.get(key)
    if seen is not None:
        if seen.identity != identity or seen.offsets != {left[1]:left[2],right[1]:right[2]}:
            raise ValueError("FITQ shard changed while using cached experts")
        if seen.rotation and not getattr(staging,"last_scan",False):
            selected = choose(schedule,seen.rotation.count,exclude,priority=frequencies(schedule))
            seen.rotation.begin(seen,selected)
        return seen
    if owner.frozen:
        return
    available = min(owner.remaining,_host_headroom())
    allowance = getattr(owner,"fitq_row_plan",{}).get(key,owner.fitq_row_bytes)
    limit = min(4096,allowance//sum(strides),available//sum(strides))
    if limit < 1:
        return
    front = getattr(owner,"fitq_resident_policy","off")=="heads"
    if front:
        from .t8_fitq_residency import front_rows,complete_prefix
        selected = front_rows(schedule,limit,exclude)
    else:
        selected = choose(schedule,limit,exclude)
    if not selected:
        return
    try:
        pool = None
        if owner.rotate_rows:
            pool = owner.row_pool.get(strides)
            if pool is None and (limit+len(selected))*sum(strides) <= available:
                from .t8_row_pool import Pool
                pool = owner.row_pool[strides] = Pool(limit,strides)
                owner.remaining -= pool.extra_bytes
                owner.ram_used += pool.extra_bytes
            if pool is not None:
                selected = selected[:pool.capacity]
        rows = HeadRows(selected,(left[2],right[2]),identity,strides=strides,pool=pool)
    except (RuntimeError, MemoryError, ValueError) as exc:
        logging.getLogger(__name__).warning("Skipping FITQ row allocation: %s",exc)
        return
    if front:
        rows.resident_end = complete_prefix(selected)
    owner.row_layers[key] = rows
    owner.remaining -= rows.size
    owner.ram_used += rows.size
    return rows


def _plan_scales(handle,path,cache, *, compact=None):
    """Keep scales close to the GEMM. Batch 32 scale tensors into one transfer per layer."""
    from .t8_bulk import BulkCache, MAX_BYTES
    path = Path(path)
    stat = path.stat()
    offsets = _tensor_offsets(str(path),stat.st_size,stat.st_mtime_ns) or {}
    reserve = 0
    available = cache.vram_remaining
    if available:
        cache._gpu_keys = set()
    for i in range(2,38):
        for h in range(16):
            for name,n in (("w13",4096),("w2",512)):
                size = 256*n*4
                if size <= available:
                    cache._gpu_keys.add(f"block.layers.{i}.mlp.heads.{h}.{name}.s_row")
                    available -= size
                else:
                    reserve += size
    # Reserve the unconditional parameters before large tensors that the
    # projector can stream by modality. A layer with private copies of all
    # of its small linears would exhaust the prepared-layer allowance.
    required = (".linear_g.weight",".router.weight",".mhc_attn.proj.weight",".mhc_mlp.proj.weight")
    from .t8_bf_store import order
    for key,(a,b) in order(offsets.items(),required,compact):
        if (key.startswith("block.layers.") and key.endswith(".weight")
                and 1024**2 <= b-a <= min(available,MAX_BYTES)):
            cache._gpu_keys.add(key)
            available -= b-a
    if cache._gpu_keys and cache.direct_cache and os.getenv("MAGI2_T8_BULK_CACHE","1") != "0":
        cache.bulk = BulkCache()
        cache.bulk.fill(cache,path,handle)
    return reserve


def cache_core(handle, path, cache, interrupt, options):
    """Prefer common dense projections. Remaining slots hold individual MoE heads."""
    if cache is None or cache.frozen:
        return
    from .t8_fitq_residency import core_budget
    with core_budget(cache,options,path):
        reserve = _load_core_budgeted(handle,path,cache,interrupt,options)
    if reserve is not None:
        plan_rows(cache,reserve,options)


def _load_core_budgeted(handle,path,cache,interrupt,options):
    linux_rows = (getattr(cache, "fitq_pread", False) and
                  getattr(cache, "fitq_resident_policy", "off") != "off")
    planned = (cache.direct_cache or linux_rows) and options.prefetch and cache.device.type == "cuda"
    from . import t8_bf_store as bc
    lean = planned and not linux_rows and options.ram_policy=="fitq_stream"
    if lean:
        from . import t8_core_read
        t8_core_read.reserve(handle,path,cache)
    compact=bc.eligible(handle,cache) if lean else None
    reserve = _plan_scales(handle,path,cache,compact=compact) if planned else 0
    if compact:
        path=Path(path)
        stat=path.stat()
        spans=_tensor_offsets(str(path),stat.st_size,stat.st_mtime_ns) or {}
        bc.populate(handle,path,cache,interrupt,compact,spans)
    keys = handle.keys()
    if lean:
        # Prioritize dense layers without look-ahead. The 36 routed cores
        # below can use their own streaming windows when the cache is full.
        keys = sorted(keys,key=lambda k:not k.startswith(tuple(
            f"block.layers.{n}." for n in (0,1,38,39))))
    for key in keys:
        if key.startswith("block.layers.") and key.endswith(".weight"):
            interrupt()
            if not compact or key not in cache.tensors:
                cache.get(handle,key,source=path)
    return reserve if planned else None


def plan_rows(cache, reserve, options):
    enabled = "1" if options.ram_policy in ("hot_rows","rotating_rows","fitq_stream") else "0"
    if (os.getenv("MAGI2_T8_HOT_ROWS",enabled) == "1"
            and os.getenv("MAGI2_T8_GATHER","1") != "0" and not os.getenv("MAGI2_T8_PACK_DIR")):
        cache.rotate_rows = options.ram_policy == "rotating_rows"
        # There are at most four pairs of w13/w2 byte strides. A rotating
        # layout needs one temporary set of slots for each geometry.
        geometries=4+int(bool(getattr(options,"int4_layers",())))
        per_layer = (cache.remaining-reserve)//(36+geometries*int(cache.rotate_rows))
        if per_layer >= 1024**2:
            cache.fitq_row_bytes = per_layer
            if getattr(cache, "fitq_resident_policy", "off") in ("heads", "frequency"):
                cache.fitq_core_sealed = True
                if getattr(cache,"fitq_bank_sizes",None):
                    from .t8_fitq_capacity import apportion
                    cache.fitq_row_plan = apportion(cache.remaining-reserve,cache.fitq_bank_sizes)
            if cache.rotate_rows:
                cache.row_pool = {}
