"""One-device MAGI-2 with mmap-backed blocks and bounded batches of routed experts."""
from __future__ import annotations

from pathlib import Path
from contextlib import ExitStack, nullcontext
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import magi2 as m
from . import t8_fitq_accel as fitq_accel
from . import t8_ahead, t8_routing, t8_gather, t8_unmap
from .t8_sequence import ClipGroup
from . import t8_projections, t8_branch_sum, t8_mhc, t8_qkv
from .grouped import (
    can_use_int8_grouped_mm,
    can_use_triton_swiglu,
    fast_attn_gate_mul_inplace,
    fast_mhc_mix,
    fast_mhc_post,
    fast_rms_norm,
    grouped_mm,
    grouped_mm_int8,
    prepare_groups,
    swiglu7,
    swiglu7_rotate,
)
from .magi2_config import load_config
from .t8_int4 import can_use_int4_grouped_mm, grouped_mm_int4, record_aligned, record_fused_op
from .t8_attention import AV_MODES, attend
from .memory import windows_async, trim_async_pool
from .t8_lora_runtime import projection_lora
from .weights import (
    BankReader,
    HostCache,
    Matrix,
    PinnedStaging,
    ShardWarmer,
    Swap,
    _EVICT_RESERVE_BYTES,
    _GIB,
    _readahead_capacity,
    supports_readahead,
    readahead_workers,
    _cuda_headroom,
    inspect_checkpoint,
    is_shared_part,
    rotate,
    uncached_file_ranges,
    unpack,
)

_HIGH_VRAM_INT8_HEADROOM = 10 * _GIB


def config():
    return load_config(str(Path(__file__).with_name("magi2.json")))


def chunks(sizes, step):
    """Contiguous token intervals with their modality and corresponding RMSNorm sizes."""
    start = 0
    for i, size in enumerate(sizes):
        for part in t8_projections.intervals(sizes,i,step):
            n = part.stop - part.start
            yield slice(start+part.start,start+part.stop), i, [n if j == i else 0 for j in range(len(sizes))]
        start += size


def _base_input(matrix, x):
    # FITQ signs and FWHT apply only to the compressed base matrix. The
    # LoRA branch still consumes its original, unrotated activation.
    return matrix.encode(x) if getattr(matrix, "fmt", None) == "fitq2" else x


class Projector(torch.nn.Module):
    def __init__(self, source, matrix, key=None):
        super().__init__()
        self.matrix = matrix
        self.key = key
        self.out_features = source.out_features
        self.num_modality = source.num_modality

    def lora(self, x):
        return projection_lora(self.key, self.matrix.rotated, x)

    def weight_for(self, kind, device):
        d = self.out_features
        i = kind if self.num_modality > 1 else 0
        return self.matrix.materialize(i*d, (i+1)*d, device)

    def forward(self, x, step, *, rotated=False, clips=None):
        # Split/merge projections have one weight across all modalities.
        weight = fitq_accel.weight(self.matrix,self.weight_for(0,x.device))
        out = x.new_empty(len(x), self.out_features)
        need_rotate = self.matrix.rotated and not rotated
        fitq = getattr(self.matrix,"fmt",None) == "fitq2"
        delta = self.lora(x)
        if clips is not None:
            for src, dst in t8_projections.blocks(x,out,step if need_rotate or fitq else len(x),clips):
                u = rotate(src) if need_rotate else src
                fitq_accel.linear(_base_input(self.matrix,u),weight,out=dst)
                if delta is not None:
                    for a,b in zip(u.split(step),dst.split(step)):
                        delta(a,b)
                del u
            return out
        if not need_rotate and not fitq:
            torch.mm(x, weight.T, out=out)
            if delta is not None:
                for src, dst in zip(x.split(step), out.split(step)):
                    delta(src, dst)
            return out
        for src, dst in zip(x.split(step), out.split(step)):
            u = rotate(src) if need_rotate else src
            fitq_accel.linear(_base_input(self.matrix,u),weight,out=dst)
            if delta is not None:
                delta(u, dst)
            del u
        return out


def _load(handle, module, prefix, device, cache=None, *, source=None, release_map=False, fitq=None):
    """Install small tensors directly. Large projections retain just their file views."""
    for name, old in list(module.named_modules()):
        if not isinstance(old, m.GroupedLinear) or old.weight.dtype != torch.bfloat16:
            continue
        key = prefix + name + ".weight"
        matrix = (Matrix(handle, key, old.weight.shape, cache, source=source) if fitq is None
                  else fitq.matrix(handle,key,old.weight.shape,cache))
        if release_map:
            matrix.release_map(cache)
        parent, _, attr = name.rpartition(".")
        setattr(module.get_submodule(parent), attr, Projector(old, matrix, key))
    for name, param in list(module.named_parameters()) + list(module.named_buffers()):
        if name.endswith("rope.bands"):
            module.rope.bands = m._freq_bands(module.rope.head_dim // 8).to(device)
            continue
        parent, _, attr = name.rpartition(".")
        obj = module.get_submodule(parent)
        if attr in ("W_gate_up", "W_down"):
            bank = (Matrix(handle, prefix + name, param.shape, cache, source=source) if fitq is None
                    else fitq.experts(prefix + name,param.shape,cache))
            if release_map:
                bank.release_map(cache)
            if (release_map or fitq is not None) and any(
                    isinstance(part,t8_unmap.FileRows) for part in bank.parts):
                module._t8_file_rows = True
            setattr(obj, "source_" + attr, bank)
            delattr(obj, attr)
            continue
        key = prefix + name
        if cache and cache.direct_cache and name.endswith(("linear_g.weight", "router.weight",
                                                          "mhc_attn.proj.weight", "mhc_mlp.proj.weight")):
            v = cache.get(handle, key, source=source)
        else:
            v = handle.get_tensor(key)
        if v.dtype != param.dtype or v.shape != param.shape:
            raise ValueError(f"Unexpected tensor {prefix}{name}, got {v.dtype} {list(v.shape)}")
        # Only used while preparing a step. Keep the 480 MiB text projection
        # on its CPU mapping across the 40 transformer layers.
        if not (isinstance(module, m.PreAdapter) and parent == "text_embedder"):
            v = v.to(device)
        if isinstance(param, torch.nn.Parameter):
            v = torch.nn.Parameter(v, requires_grad=False)
        setattr(obj, attr, v)
    return module.eval()


def _ffn(x, gate_up, down, sizes, options, add_to=None, *, rotated=False, clips=None):
    """Reuse the active modality's two matrices across bounded token chunks."""
    result = torch.empty_like(x) if add_to is None else add_to
    g, p = gate_up.matrix, down.matrix
    need_rotate = g.rotated and not rotated
    fuse_rot = _fuse_rotation(p, options)
    gate_delta, down_delta = gate_up.lora(x), down.lora(x)
    for i, (rows, dst) in enumerate(zip(x.split(sizes), result.split(sizes))):
        if not len(rows):
            continue
        n, d = gate_up.out_features, down.out_features
        left = fitq_accel.weight(g,g.materialize(i*n,(i+1)*n,x.device))
        right = fitq_accel.weight(p,p.materialize(i*d,(i+1)*d,x.device))
        if clips is not None:
            if add_to is not None or len(sizes) != 1:
                raise ValueError("Clip reordering is only for the shared feed-forward projection")
            pairs = t8_projections.blocks(rows,dst,options.token_chunk,clips)
        elif isinstance(sizes,t8_projections.Boundaries):
            pairs = ((rows[sl],dst[sl]) for sl in t8_projections.intervals(sizes,i,options.token_chunk))
        else:
            pairs = zip(rows.split(options.token_chunk),dst.split(options.token_chunk))
        for a, b in pairs:
            u = rotate(a) if need_rotate else a
            pair = fitq_accel.linear(_base_input(g,u),left)
            if gate_delta is not None:
                gate_delta(u, pair, i)
            del u
            if fuse_rot:
                projected = swiglu7_rotate(pair, fast=True)
                del pair
            else:
                h = swiglu7(pair, fast=options.fast_grouped_mm)
                del pair
                projected = rotate(h) if p.rotated else h
                del h
            base = _base_input(p,projected)
            y = fitq_accel.linear(base,right,out=b if add_to is None else None)
            del base
            if down_delta is not None:
                down_delta(projected, y, i)
            if add_to is not None:
                b.add_(y)
            del projected, y
        del left, right
    return result


def _experts(moe, x, options, interrupt, staging=None, *, on_consumed=None, ahead=None):
    """Route experts and stream paired gate/up and down tiles.

    Preserves the bounded one-head-at-a-time path for non-INT8 formats and
    low-VRAM devices. Uses continuous cross-head pipelining for INT8 only when
    ample VRAM headroom is available.
    """
    rows, d, E, H = len(x), moe.d_head, moe.num_experts, moe.num_heads
    src = x.view(rows, H, d)
    gate, down = moe.source_W_gate_up, moe.source_W_down
    out = torch.empty_like(src)
    prefetch = options.prefetch and x.is_cuda
    routing = moe.router.weight.view(H, E, d)
    bias = moe.router.expert_bias.view(H, E)
    high_vram_int8 = (
        gate.fmt == "int8_tensorwise" and down.fmt == "int8_tensorwise"
        and options.fast_grouped_mm and x.is_cuda
        and _cuda_headroom(x.device) >= max(_HIGH_VRAM_INT8_HEADROOM, rows * 96 * 1024 + 2 * _GIB)
    )
    reader_cls = BankReader
    if gate.fmt == "fitq2":
        from .t8_fitq import Reader
        reader_cls = Reader
    scope = (nullcontext(ahead) if ahead is not None else
             reader_cls(gate, down, x.device, prefetch, staging=staging, on_consumed=on_consumed))
    with scope as reader:
        if high_vram_int8:
            return _heads_int8_high_vram(moe, options, interrupt, reader, src, out, routing, bias)
        return _heads(moe, options, interrupt, reader, src, out, routing, bias)


def _slice_bank(fmt, parts, lo, hi):
    if lo == 0 and hi == parts[0].shape[0]:
        return parts
    return [t if is_shared_part(fmt,i) else t[lo:hi] for i,t in enumerate(parts)]


def _expert_chunks(lengths, limit):
    """Yield (e_lo, e_hi, offset, count, sub_lengths) groups bounded by limit rows.

    Keeps whole experts intact whenever an expert fits within limit, avoiding
    partial-tile weight re-reads and letting non-INT8 batches unpack only the
    active expert slice without holding gate and down weights together.
    """
    n_experts = len(lengths)
    i = 0
    offset = 0
    while i < n_experts:
        if lengths[i] == 0:
            i += 1
            continue
        if lengths[i] > limit:
            yield i, i + 1, offset, lengths[i], None
            offset += lengths[i]
            i += 1
            continue
        e_lo = i
        e_hi = i + 1
        chunk_rows = 0
        while i < n_experts and chunk_rows + lengths[i] <= limit:
            if lengths[i]:
                chunk_rows += lengths[i]
                e_hi = i + 1
            i += 1
        yield e_lo, e_hi, offset, chunk_rows, lengths[e_lo:e_hi]
        offset += chunk_rows


def _fuse_rotation(matrix, options):
    return (matrix.rotated and options.fast_grouped_mm and
            (matrix.fmt == "int8_tensorwise" or
             (matrix.fmt == "convrot_w4a4" and options.int4_kernel not in ("unpack","aligned"))))


def _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                      options, limit, acc):
    idx = tokens[begin:end]
    fuse_gate = (gate.fmt == "int8_tensorwise" and options.fast_grouped_mm
                 and can_use_int8_grouped_mm(head.device, gs))
    fuse_down = (down.fmt == "int8_tensorwise" and options.fast_grouped_mm
                 and can_use_int8_grouped_mm(head.device, ds))
    # The tile decoder repeats work across row tiles. The local SM120
    # benchmark retains a margin over unpack through 256 rows per expert.
    # Keep a smaller threshold for devices without that measurement.
    mode = options.int4_kernel
    threshold = 256 if head.is_cuda and torch.cuda.get_device_capability(head.device) == (12, 0) else 64
    # In per-clip mode a neighbouring shot must not switch the operator
    # solely by changing the number of rows routed into an expert batch.
    fixed = getattr(options,"projection_policy","packed") == "per_clip"
    use_w4 = options.fast_grouped_mm and (mode in ("fused", "aligned", "approx", "w4a8", "dual8") or
              (mode == "auto" and (fixed or end - begin <= threshold * len(lengths))))
    w4_gate = use_w4 and gate.fmt == "convrot_w4a4" and can_use_int4_grouped_mm(head.device, gs)
    w4_down = use_w4 and down.fmt == "convrot_w4a4" and can_use_int4_grouped_mm(head.device, ds)
    fitq = gate.fmt == "fitq2"
    if fitq:
        from . import t8_fitq_mm, t8_fitq_gate
        from .t8_fitq_codec import rotate as signed_rotate
        fuse_signed = t8_fitq_gate.enabled(head.device, options)
        expert_mode = fitq_accel.expert_mode(head,options,gate,down)
    fuse_rot = _fuse_rotation(down, options)
    for lo, hi, offset, count, sizes in _expert_chunks(lengths, limit):
        gs_sub = _slice_bank(gate.fmt, gs, lo, hi)
        ds_sub = _slice_bank(down.fmt, ds, lo, hi)
        # One oversized expert can span several token tiles. Unpack it
        # only once. Normal groups can release gate weights before down.
        dot = t8_fitq_mm.choose(head.device,options,count,hi-lo) if fitq else 0
        fast_mode = expert_mode if fitq and not dot and count <= limit else None
        wg = (None if dot or fast_mode else gate.decode(gs_sub) if fitq else
              None if (fuse_gate or w4_gate) else unpack(gate.fmt, gs_sub))
        wd = None
        for sub in range(0, count, limit):
            start = offset + sub
            stop = min(start + limit, offset + count)
            take = idx[start:stop]
            groups = prepare_groups(sizes if sizes is not None else (stop - start,))
            y = (fitq_accel.accelerated_pair(head,take,gate,down,gs_sub,ds_sub,groups)
                 if fast_mode == "int8" and fuse_signed else None)
            if y is None:
                inp = head.index_select(0, take)
                if fast_mode:
                    pair = fitq_accel.run(inp,gate,gs_sub,groups,fast_mode)
                elif dot:
                    pair = t8_fitq_mm.project(inp,gs_sub,groups,gate,dot)
                elif w4_gate:
                    pair = grouped_mm_int4(inp, *gs_sub, groups, scale_after_dot=mode == "approx",
                                           int8_inputs=mode == "w4a8", dual8=mode == "dual8", aligned=mode == "aligned")
                elif fuse_gate:
                    pair = grouped_mm_int8(inp, gs_sub[0], gs_sub[1], groups, fast=True)
                else:
                    pair = grouped_mm(inp, wg, groups, fast=options.fast_grouped_mm)
                del inp
                if stop == offset + count:
                    del wg
                if fuse_rot:
                    args = swiglu7_rotate(pair, fast=True)
                elif fitq:
                    sign = ds_sub[2][0]
                    args = t8_fitq_gate.apply(pair,sign,down.block) if fuse_signed else None
                    if args is None:
                        args = signed_rotate(swiglu7(pair, fast=options.fast_grouped_mm),sign,down.block)
                else:
                    hidden = swiglu7(pair, fast=options.fast_grouped_mm)
                    args = rotate(hidden) if down.rotated else hidden
                    del hidden
                del pair
                if fast_mode:
                    y = fitq_accel.run(args,down,ds_sub,groups,fast_mode)
                elif dot:
                    y = t8_fitq_mm.project(args,ds_sub,groups,down,dot)
                elif w4_down:
                    y = grouped_mm_int4(args, *ds_sub, groups, scale_after_dot=mode == "approx",
                                        int8_inputs=mode == "w4a8", dual8=mode == "dual8", aligned=mode == "aligned")
                elif fuse_down:
                    y = grouped_mm_int8(args, ds_sub[0], ds_sub[1], groups, fast=True)
                else:
                    if wd is None:
                        wd = down.decode(ds_sub) if down.fmt == "fitq2" else unpack(down.fmt, ds_sub)
                    y = grouped_mm(args, wd, groups, fast=options.fast_grouped_mm)
                del args
            scale = weights[begin + start:begin + stop]
            if isinstance(acc,(t8_projections.CompactSum,t8_branch_sum.StreamingSum)):
                acc.write(begin+start,y)
            elif isinstance(acc,t8_projections.BranchSum):
                acc.write(begin+start,y.float().mul_(scale[:,None]))
            else:
                acc.index_add_(0, take, y.float().mul_(scale[:, None]))
            del y
        del wd


def _active_spans(counts, batch):
    """Omit unselected banks, preserving contiguous reads and exact routing.

    Short previews can have many unused experts. Bridge isolated small gaps
    instead of submitting another pair of I/O jobs for each idle expert.
    """
    n = len(counts)
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        while start < stop and not counts[start]:
            start += 1
        if start == stop:
            continue
        while not counts[stop - 1]:
            stop -= 1
        if stop - start >= 5 and 0 in counts[start:stop]:
            last = start
            for i in range(start + 1, stop):
                if counts[i]:
                    if i - last > 3:
                        yield start, last + 1
                        start = i
                    last = i
        yield start, stop


def _coalesced_spans(counts, batch):
    """One launch per occupied batch. Direct scatter I/O skips inner holes."""
    for start in range(0,len(counts),batch):
        stop = min(len(counts),start+batch)
        while start < stop and counts[start] == 0:
            start += 1
        if start < stop:
            while not counts[stop-1]:
                stop -= 1
            yield start,stop


def _accumulator(src, options, k, d, gate):
    """Return a per-head buffer constructor and whether it needs the route permutation."""
    rows = len(src)
    if (getattr(options,"int4_kernel","auto") == "aligned" and k == 8 and d == 512
            and gate.fmt in ("convrot_w4a4", "fitq2") and rows):
        need = rows*k*d*2
        if (need <= t8_projections.MAX_COMPACT and
                (not src.is_cuda or _cuda_headroom(src.device) >= 2*_GIB + need)):
            return lambda order,w:record_aligned(t8_projections.CompactSum(order,w,rows,d,serial=True)), True
        return lambda order,w:record_aligned(t8_branch_sum.StreamingSum(order,w,rows,d),True), True
    rule = getattr(options,"projection_policy","packed")
    policy = getattr(options,'ram_policy','standard')
    need = rows*k*d*2
    wide = (rule=="per_clip" and policy=="rotating_rows" and k==8 and d==512
            and t8_projections.MAX_COMPACT < need <= t8_projections.MAX_WIDE_COMPACT
            and getattr(options,"io_profile",None)=="windows_nvme" and src.is_cuda and not torch.version.hip
            and torch.cuda.get_device_capability(src.device)==(12,0)
            and _cuda_headroom(src.device) >= 3*_GIB + need)
    if t8_projections.compact_slots(rule,src,k,d,policy,wide=wide):
        return lambda order,w:t8_projections.CompactSum(order,w,rows,d,wide=wide), True
    if t8_projections.ordered_slots(rule,rows,k,d):
        return lambda order,w:t8_projections.BranchSum(order,rows,d), True
    # Avoid unordered FP32 index_add_ for long single clips. When the
    # eight term buffer no longer fits, write once per token per chunk
    # in ascending expert order, carrying only one FP32 result per head.
    if (rule=="per_clip" and policy in ("hot_rows","fitq_stream")
            and k==8 and d==512 and 0<rows<=86016 and gate.fmt in ("fitq2","convrot_w4a4")
            and getattr(options,"io_profile",None) in ("windows_nvme", "linux_pread")
            and getattr(options,"expert_policy",None)=="full"
            and getattr(options,"int4_kernel","auto") in ("auto","unpack")
            and src.is_cuda and src.dtype==torch.bfloat16 and not torch.version.hip
            and not os.getenv("MAGI2_T8_COMPACT_SUM")
            and t8_branch_sum.triton is not None and t8_branch_sum._round is not None):
        if need<=t8_projections.MAX_COMPACT and _cuda_headroom(src.device)>=2*_GIB+need:
            record_fused_op("ordered_long")
            return lambda order,w:t8_projections.CompactSum(order,w,rows,d,serial=True),True
        record_fused_op("ordered_long_stream")
        return lambda order,w:t8_branch_sum.StreamingSum(order,w,rows,d),True
    return lambda order,w:torch.zeros(rows,d,device=src.device,dtype=torch.float32), False


def _heads_pipelined(moe, options, interrupt, reader, src, out, routing, bias, *, limit):
    """Upfront all-head routing, in-place rotation, and continuous cross-head BankReader pipelining."""
    rows, H, d = src.shape
    E, batch = moe.num_experts, options.experts_per_batch
    gate, down = reader.gate, reader.down
    sort_dtype = torch.int16 if E <= 32767 else torch.int32
    tokens_by_head, weights_by_head = [], []
    allocate, ordered = _accumulator(src,options,moe.top_k,d,gate)
    slots_by_head = []
    # E is fixed. CUDA bincount must first obtain the largest index on the
    # host, which serializes every head. Transfer one histogram for all heads.
    policy = t8_routing.active()
    histogram = torch.zeros(H, E + int(policy is not None), device=src.device, dtype=torch.int32)
    ones = torch.ones(rows * moe.top_k, device=src.device, dtype=torch.int32)
    for h in range(H):
        interrupt()
        scores = torch.sigmoid(t8_projections.router(src[:, h],routing[h],getattr(moe,"_t8_clips",None)))
        ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
        w = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
        if policy is not None:
            ids, w = policy.route(h, E, ids, w)
        flat = ids.flatten()
        order = flat.to(sort_dtype).argsort(stable=True)
        histogram[h].scatter_add_(0, flat, ones)
        tokens_by_head.append((order // moe.top_k).to(torch.int32))
        weights_by_head.append(w.flatten()[order])
        if ordered:
            slots_by_head.append(order)
        del scores, flat, ids, order, w
    counts_all = histogram[:, :E].tolist()
    del histogram, ones

    # Rotate src in place in bounded chunks so we never allocate a second full [rows, H, d] tensor.
    if gate.rotated:
        for chunk in src.split(options.token_chunk):
            chunk.copy_(rotate(chunk))

    schedule = []
    can_join = (gate.fmt in ("convrot_w4a4", "fitq2") and down.fmt == gate.fmt and hasattr(reader,"set_routes"))
    join = t8_gather.window(options,policy is not None) if can_join else "0"
    coalesce = join == "1"
    parts = _coalesced_spans if coalesce else _active_spans
    for h in range(H):
        counts = counts_all[h]
        begin = 0
        for i, stop in parts(counts, batch):
            lengths = counts[i:stop]
            total = sum(lengths)
            schedule.append((h, h*E + i, h*E + stop, lengths, begin, begin + total))
            begin += total
        if not begin:
            out[:, h].zero_()

    if join in ("exact", "128", "256") and reader.pool is not None:
        batches = t8_gather.io_batches(reader,schedule,batch if join == "exact" else int(join))
    else:
        raw_spans = [(lo, hi) for _, lo, hi, _, _, _ in schedule]
        if options.io_profile in ("windows_nvme", "linux_pread") and hasattr(reader, "set_routes"):
            reader.set_routes(schedule)
        batches = reader.batches(raw_spans)
    cur_h = -1
    throttle = reader.pool is not None or windows_async(src.device)
    acc = head = tokens = weights = None
    events = []
    for (h, lo, hi, lengths, begin, end), (gs, ds) in zip(schedule, batches, strict=True):
        if h != cur_h:
            if cur_h >= 0:
                out[:, cur_h].copy_(acc.finish() if ordered else acc)
                del acc
                if ordered:
                    slots_by_head[cur_h] = None
                tokens_by_head[cur_h] = weights_by_head[cur_h] = None
            interrupt()
            cur_h = h
            head = gate.encode(src[:,h],h) if gate.fmt == "fitq2" else src[:, h]
            tokens = tokens_by_head[h]
            weights = weights_by_head[h]
            acc = allocate(slots_by_head[h] if ordered else None,weights)
        if len(events) >= 2:
            events.pop(0).synchronize()
        _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                          options, limit, acc)
        if throttle:
            events.append(torch.cuda.current_stream(src.device).record_event())
        del gs, ds
    if cur_h >= 0:
        out[:, cur_h].copy_(acc.finish() if ordered else acc)
        del acc
    return out.flatten(1)


def _heads(moe, options, interrupt, reader, src, out, routing, bias, *, limit=None):
    """Low-VRAM one-head-at-a-time streaming path; pipelines across heads when VRAM headroom allows."""
    rows, H, d = src.shape
    E, batch = moe.num_experts, options.experts_per_batch
    gate, down = reader.gate, reader.down
    if (limit is None and src.is_cuda and reader.pool is not None and gate.fmt=="fitq2"
            and getattr(options,"ram_policy",None)=="fitq_stream" and not torch.version.hip
            and torch.cuda.get_device_capability(src.device)==(12,0)):
        from .t8_core_read import routed_limit
        lean = routed_limit(options, rows, H, d, moe.top_k, _cuda_headroom(src.device))
        if lean and can_use_triton_swiglu(src.device, src.dtype):
            record_fused_op("fitq_compact_prefetch")
            return _heads_pipelined(moe, options, interrupt, reader, src, out, routing, bias, limit=lean)
    if (src.is_cuda and (reader.pool is not None or reader._on_device) and H > 1
            and _cuda_headroom(src.device) >= max(4 * _GIB, rows * 64 * 1024 + 2 * _GIB)):
        triton_swiglu = can_use_triton_swiglu(src.device, src.dtype)
        eff_limit = (limit if limit is not None
                     else min(16384, max(2048, options.token_chunk * (32 if triton_swiglu else 8))))
        return _heads_pipelined(moe, options, interrupt, reader, src, out, routing, bias, limit=eff_limit)
    if limit is None:
        limit = max(2048, options.token_chunk * 8)
    sort_dtype = torch.int16 if E <= 32767 else torch.int32
    throttle = reader.pool is not None or windows_async(src.device)
    policy = t8_routing.active()
    allocate, ordered = _accumulator(src,options,moe.top_k,d,gate)
    for h in range(H):
        interrupt()
        head = src[:, h]
        scores = torch.sigmoid(t8_projections.router(head,routing[h],getattr(moe,"_t8_clips",None)))
        ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
        weights = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
        if policy is not None:
            ids, weights = policy.route(h, E, ids, weights)
        flat = ids.flatten()
        order = flat.to(sort_dtype).argsort(stable=True)
        counts = torch.bincount(flat, minlength=E)[:E].tolist()
        tokens, weights = order // moe.top_k, weights.flatten()[order]
        acc = allocate(order,weights)
        del scores, flat, ids, order
        if gate.rotated:
            head = rotate(head)
        elif gate.fmt == "fitq2":
            head = gate.encode(head,h)
        spans = [(h*E+i, h*E+j) for i, j in _active_spans(counts, batch)]
        if (getattr(getattr(gate, "row_owner", None), "fitq_pread", False)
                and reader.pool is not None and spans):
            # A low-VRAM run learns one head at a time. Reserve a bounded prefix
            # on the first head without changing its compute or transfer order.
            reader.set_head_routes(h, E, counts)
        begin = 0
        # A small queue of CUDA events prevents an unbounded backlog of GPU staging buffers.
        events = []
        for (lo, hi), (gs, ds) in zip(spans, reader.batches(spans)):
            lengths = counts[lo-h*E:hi-h*E]
            end = begin + sum(lengths)
            if len(events) >= 2:
                events.pop(0).synchronize()
            _run_expert_batch(head, tokens, weights, begin, end, lengths, gs, ds, gate, down,
                              options, limit, acc)
            if throttle:
                events.append(torch.cuda.current_stream(src.device).record_event())
            del gs, ds
            begin = end
        out[:, h].copy_(acc.finish() if ordered else acc)
        del acc, head
    return out.flatten(1)


def _heads_int8_high_vram(moe, options, interrupt, reader, src, out, routing, bias):
    """High-VRAM INT8 path: upfront all-head routing, in-place rotation, and cross-head pipelining."""
    triton_swiglu = can_use_triton_swiglu(src.device, src.dtype)
    limit = min(16384, max(2048, options.token_chunk * (32 if triton_swiglu else 8)))
    return _heads_pipelined(moe, options, interrupt, reader, src, out, routing, bias, limit=limit)


def _norm_modality_inplace(norm, x, sizes, token_chunk):
    """Apply RMSNorm in place per modality slice, using fused CUDA RMSNorm when available."""
    w_all = norm.weight.view(norm.num_modality, -1)
    start = 0
    for i, size in enumerate(sizes):
        if not size:
            continue
        sl = slice(start, start + size)
        w = w_all[i if norm.num_modality > 1 else 0]
        if fast_rms_norm(x[sl], w, norm.eps, norm.out_dtype or x.dtype, out=x[sl]) is None:
            for off in range(0, size, token_chunk):
                sub = slice(start + off, start + min(size, off + token_chunk))
                n = sub.stop - sub.start
                counts = [n if j == i else 0 for j in range(len(sizes))]
                x[sub].copy_(norm(x[sub], counts))
        start += size


def _pre_rotate(module, options):
    return all(
        p.matrix.rotated and (p.matrix.fmt == "int8_tensorwise" or
                              (p.matrix.fmt == "convrot_w4a4" and options.int4_kernel not in ("unpack","aligned")))
        for p in (module.split_linear, module.shared_gate_up_proj, module.modality_gate_up_proj)
    )


def _mlp(module, x, ctx, options, interrupt, staging=None, *, on_consumed=None, ahead=None):
    _norm_modality_inplace(module.pre_norm, x, ctx.sizes, options.token_chunk)
    if isinstance(module, m.MLP):
        return _ffn(x, module.gate_up_proj, module.down_proj, ctx.sizes, options)
    pre_rotated = _pre_rotate(module,options)
    if pre_rotated:
        for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
            x[sl].copy_(rotate(x[sl]))
    clips = getattr(ctx.sizes,"clips",None)
    extra = {"clips":clips} if clips is not None else {}
    if clips is not None or hasattr(module.moe_mlp,"_t8_clips"):
        module.moe_mlp._t8_clips = clips
    def shared_mlp():
        result = _ffn(x, module.shared_gate_up_proj, module.shared_down_proj, [len(x)], options,
                      rotated=pre_rotated,**extra)
        _ffn(x, module.modality_gate_up_proj, module.modality_down_proj, ctx.sizes, options,
             add_to=result, rotated=pre_rotated)
        return result

    shared = shared_mlp() if ahead is not None else None
    try:
        if hasattr(module.moe_mlp,"_t8_native_experts"):
            if ahead is not None or on_consumed is not None:
                raise RuntimeError("Invalid shared reader for mixed MAGI-2 experts")
            from . import t8_select
            routed = t8_select.execute(module.moe_mlp,
                        module.split_linear(x,options.token_chunk,rotated=pre_rotated,**extra),
                        ctx.sizes,options,interrupt,staging,t8_routing.active())
        else:
            routed = _experts(module.moe_mlp, module.split_linear(x, options.token_chunk, rotated=pre_rotated,**extra),
                              options, interrupt, staging=staging, on_consumed=on_consumed, ahead=ahead)
    finally:
        if hasattr(module.moe_mlp,"_t8_clips"):
            module.moe_mlp._t8_clips = None
    routed = module.merge_linear(routed, options.token_chunk,**extra)
    if shared is None:
        shared = shared_mlp()
    return routed.add_(shared)


def _attention(a, x, rope, ctx, options):
    """Bound FP32 Q/K normalization, rotary and gate work to a slice of the sequence."""
    H, G, D = a.num_heads_q, a.num_heads_kv, a.head_dim
    n_rows = len(x)
    gates = x.new_empty((n_rows, H), dtype=torch.float32)
    q = x.new_empty((n_rows, H, D))
    k = x.new_empty((n_rows, G, D))
    v = torch.empty_like(k)
    is_identity = getattr(ctx, "_is_identity", None)
    if is_identity is None:
        is_identity = bool(torch.equal(ctx.perm, torch.arange(n_rows, device=ctx.perm.device)))
        ctx._is_identity = is_identity
    pre_w = a.pre_norm.weight.view(a.pre_norm.num_modality, -1)
    # Construct Q/K/V directly in sequence order. Holding a second copy of
    # every token's unnormalized QKV is expensive at 720p.
    qkv_delta = a.linear_qkv.lora(x)
    fuse_qkv = t8_qkv.supported(x, H, G, D)
    merge_qk = fuse_qkv and not (getattr(options,"fitq_qk_rope","auto")=="torch"
                                and getattr(a.linear_qkv.matrix,"fmt",None)=="fitq2")
    active = -1
    for sl, kind, sizes in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_qkv.num_modality > 1 else 0
        if idx != active:
            w = fitq_accel.weight(a.linear_qkv.matrix,a.linear_qkv.weight_for(idx,x.device))
            active = idx
        pw = pre_w[kind if a.pre_norm.num_modality > 1 else 0]
        rows = fast_rms_norm(x[sl], pw, a.pre_norm.eps, a.pre_norm.out_dtype or x.dtype)
        if rows is None:
            rows = a.pre_norm(x[sl], sizes)
        gates[sl].copy_(a.linear_g(rows.float(), sizes).sigmoid_())
        u = rotate(rows) if a.linear_qkv.matrix.rotated else rows
        raw = fitq_accel.linear(_base_input(a.linear_qkv.matrix,u),w)
        if qkv_delta is not None:
            qkv_delta(u, raw, idx)
        del u
        if merge_qk and t8_qkv.try_merge(raw, a, kind, sizes, rope, ctx.perm, q, k, v, sl.start, is_identity):
            continue
        qr, kr, vr = raw.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        pos = sl if is_identity else ctx.perm[sl]
        coord = rope[pos]
        q[pos] = m.apply_rope(a.q_norm(qr.reshape(-1, H, D), sizes), coord)
        k[pos] = m.apply_rope(a.k_norm(kr.reshape(-1, G, D), sizes), coord)
        v[pos] = vr.reshape(-1, G, D)
        del qr, kr, vr
    del raw, w, rows, qkv_delta
    # Only token-local projections, experts and normalization are shared.
    # Attention must never read a key/value from another seed.
    segment = getattr(ctx, "segment_rows", None)
    video_rows = getattr(ctx, "video_rows", 0)
    prefix = getattr(ctx, "protected_prefix", 0)
    regions = getattr(ctx, "attention_regions", None)
    aux_rows = getattr(ctx, "nonvideo_rows", None) if options.attention in AV_MODES else None
    if segment or regions:
        if not regions:
            regions = ((start, segment, video_rows, prefix) for start in range(0, n_rows, segment))
        for j,(start, length, video_length, keep) in enumerate(regions):
            sl = slice(start, start + length)
            part = attend(q[sl], k[sl], v[sl], a.sinks, length, video_length,
                          options.attention, m.attention_with_sinks, protected_prefix=keep,
                          **({"nonvideo_rows": aux_rows[j]} if aux_rows else {}))
            if part.data_ptr() != q[sl].data_ptr():
                q[sl].copy_(part)
        attended = q
    else:
        attended = attend(q, k, v, a.sinks, ctx.valid, video_rows, options.attention, m.attention_with_sinks,
                          protected_prefix=prefix, **({"nonvideo_rows": aux_rows[0]} if aux_rows else {}))
    del q, k, v
    # x is scratch owned by this branch. Reuse it for the output projection.
    proj_delta = a.linear_proj.lora(x)
    if (is_identity and a.linear_proj.num_modality == 1
            and not a.linear_proj.matrix.rotated
            and getattr(a.linear_proj.matrix,"fmt",None) != "fitq2"
            and fast_attn_gate_mul_inplace(attended, gates)):
        w = a.linear_proj.weight_for(0, x.device)
        u = attended.flatten(1)
        torch.mm(u, w.T, out=x)
        if proj_delta is not None:
            for src, dst in zip(u.split(options.token_chunk), x.split(options.token_chunk)):
                proj_delta(src, dst)
        return x
    active = -1
    for sl, kind, _ in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_proj.num_modality > 1 else 0
        if idx != active:
            w = fitq_accel.weight(a.linear_proj.matrix,a.linear_proj.weight_for(idx,x.device))
            active = idx
        part = t8_qkv.try_gate(attended, gates, ctx.perm, sl, is_identity) if fuse_qkv else None
        if part is None:
            src_att = attended[sl] if is_identity else attended[ctx.perm[sl]]
            part = src_att.float().mul_(gates[sl, :, None]).flatten(1).bfloat16()
            del src_att
        u = rotate(part) if a.linear_proj.matrix.rotated else part
        fitq_accel.linear(_base_input(a.linear_proj.matrix,u),w,out=x[sl])
        if proj_delta is not None:
            proj_delta(u, x[sl], idx)
        del u
    return x


def _branch_inputs(branch, s, sizes, token_chunk):
    """Keep the wide projections chunked but batch the independent 4x4 normalizations."""
    rows, streams, width = s.shape
    x = s.new_empty(rows, width)
    post = s.new_empty(rows, streams)
    logits = s.new_empty(rows, streams, streams, dtype=torch.float32)
    use_fast = (streams == 4 and s.is_cuda and s.dtype == torch.bfloat16 and s.is_contiguous())
    if use_fast:
        pre_all = s.new_empty(rows, streams, dtype=torch.float32)
        xn_buf = s.new_empty(min(rows, token_chunk), streams * width, dtype=torch.float32)
        fast_ok = True
        for sl, _, counts in chunks(sizes, token_chunk):
            n = sl.stop - sl.start
            xn = fast_rms_norm(s[sl].view(n, streams * width), None, 1e-6, torch.float32, out=xn_buf[:n])
            if xn is None:
                fast_ok = False
                break
            h = branch.proj(xn, counts) + branch.bias
            pre_s, post_s, res_s = h.split([streams, streams, streams * streams], dim=-1)
            pre_all[sl] = pre_s
            post[sl] = (2 * torch.sigmoid(post_s)).to(s.dtype)
            logits[sl] = res_s.view(n, streams, streams)
        del xn_buf
        if fast_ok and fast_mhc_mix(s, pre_all, x):
            del pre_all
        else:
            del pre_all
            fast_ok = False
        if not fast_ok:
            for sl, _, counts in chunks(sizes, token_chunk):
                post[sl], logits[sl], x[sl] = branch.project_streams(s[sl], counts)
    else:
        for sl, _, counts in chunks(sizes, token_chunk):
            post[sl], logits[sl], x[sl] = branch.project_streams(s[sl], counts)
    # Each iteration reduces only the stream axes. Do all 20 in FP32,
    # amortizing dispatch across modalities without enlarging the projections.
    res = s.new_empty(logits.shape)
    for src, dst in zip(logits.split(16384), res.split(16384)):
        if t8_mhc.try_normalize(branch, src, dst):
            record_fused_op("mhc_sinkhorn")
        else:
            dst.copy_(branch.sinkhorn(src))
    return post, res, x


@torch.inference_mode()
def run_layer(path, i, hidden, rope, ctx, cfg, options=Swap(), interrupt=lambda: None, cache=None,
              *, staging=None, on_consumed=None):
    """Update a contiguous, modality-sorted hidden state in place."""
    trim_async_pool(hidden.device)
    unmap = (t8_unmap.enabled(options, hidden.device) and i in cfg.moe_config.moe_layers)
    layers = getattr(staging,"prepared",None) if unmap and cache is not None else None
    layer = layers.find(i,path,cache,cfg,hidden.device) if layers is not None else None
    if layer is None:
        if layers is not None:
            from .t8_layer_cache import identity
            source = identity(path)
        from . import t8_win_maps
        opener=(t8_win_maps.acquire(staging,path) if unmap else safe_open(path, framework="pt", device="cpu"))
        with opener as f:
            with torch.device("meta"):
                layer = m.TransformerLayer(cfg, i)
            if getattr(cache,"bulk",None) is not None:
                cache.bulk.fill(cache,path,f)
            _load(f, layer, f"block.layers.{i}.", hidden.device, cache, source=path, release_map=unmap)
        del f
        if layers is not None:
            layers.register(i,source,cache,cfg,hidden.device,layer)
    if staging is not None and getattr(layer, "_t8_file_rows", False):
        staging.unmapped_layers += 1
    return _execute_layer(layer,i,hidden,rope,ctx,options,interrupt,staging,on_consumed)


def _execute_layer(layer,i,hidden,rope,ctx,options,interrupt,staging,on_consumed=None):
    with ExitStack() as stack, fitq_accel.scope(options):
        policy = t8_routing.active()
        if policy is None:
            mixed = hasattr(getattr(layer.mlp,"moe_mlp",None),"_t8_native_experts")
            ahead = None if mixed else t8_ahead.start(stack, layer, options, hidden, staging, on_consumed)
        else:
            policy.bind(i, ctx)
            ahead = None
        s = hidden.view(len(hidden), layer.n, -1)
        for is_attn, branch in ((True, layer.mhc_attn), (False, layer.mhc_mlp)):
            interrupt()
            post, res, x = _branch_inputs(branch, s, ctx.sizes, options.token_chunk)
            out = (_attention(layer.attention, x, rope, ctx, options) if is_attn
                   else _mlp(layer.mlp, x, ctx, options, interrupt, staging=staging,
                             on_consumed=on_consumed, ahead=ahead))
            del x
            if not fast_mhc_post(s, out, post, res):
                for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                    s[sl].copy_(branch.post(s[sl], out[sl], post[sl], res[sl]))
            del out, res, post
    return hidden


class StreamingTransformer:
    def __init__(self, root, options, device, on_layer, interrupt, cfg=None, *, files=None):
        self.cfg = cfg or config().arch_config
        self.cache = (HostCache(options.ram_cache_gb, options.vram_cache_gb, device)
                      if options.ram_cache_gb or options.vram_cache_gb else None)
        # A model loader can pass inspect_checkpoint's ordered result directly.
        self.files = inspect_checkpoint(root, self.cfg.num_layers) if files is None else list(files)
        if len(self.files) != self.cfg.num_layers + 1:
            raise ValueError(f"Expected MAGI-2 adapters and {self.cfg.num_layers} layer shards")
        self.fitq = Path(str(self.files[0])).name == "core.safetensors" and (
            Path(root) / "magi2_fitq_manifest.json").is_file()
        self.expert_banks = getattr(options,"expert_banks",())
        self.int4_opening = False
        self.int4_history = []
        self.priority_history = []
        if self.expert_banks:
            from .t8_hybrid import source
            self.expert_banks = source(root,self.expert_banks)
        if self.cache and (self.fitq or self.expert_banks):
            from .t8_cache_io import supported
            self.cache.direct_cache = supported(options.io_profile)
            from .t8_fitq_linux import configure
            configure(self.cache, options)
        elif self.cache and Path(root).name == "MAGI-2-INT4-ConvRot":
            self.cache.plan_int4(self.files[1:], options.io_profile, ram_policy=options.ram_policy)
            if not options.prefetch or os.getenv("MAGI2_T8_GATHER","1") == "0":
                self.cache.row_limit = 0
            if not options.prefetch:
                self.cache.ram_codec = False
        self.options, self.on_layer, self.interrupt = options, on_layer, interrupt
        self._device = torch.device(device)
        self._staging = (PinnedStaging(options.io_profile,ram_policy=options.ram_policy)
                         if options.prefetch and self._device.type == "cuda" else None)
        if self._staging is not None and os.getenv("MAGI2_T8_AUTO_IO"):
            from .t8_volumes import choose
            self._staging._t8_volumes = choose(options, fitq=self.fitq, banks=bool(self.expert_banks))
        if ((self.fitq or self.expert_banks) and self._staging is not None and self.cache and self.cache.direct_cache
                and self._staging.prepared is None and os.getenv("MAGI2_T8_LAYER_CACHE","1")=="1"):
            from .t8_layer_cache import Layers
            self._staging.prepared = Layers()
        self._disk_plan = None
        self._static = None
        self._projected_text = None
        from . import t8_win_maps
        self._shared_core = (t8_win_maps.SharedCore(self.files[0], options.io_profile)
                             if self.fitq and t8_win_maps.enabled(options.io_profile) else None)
        core_handle = (self._shared_core.open() if self._shared_core else
                       safe_open(self.files[0], framework="pt", device="cpu"))
        with core_handle as f:
            with torch.device("meta"):
                pre, post = m.PreAdapter(self.cfg), m.PostAdapter(self.cfg)
            self.pre = _load(f, pre, "pre_adapter.", device)
            self.post = _load(f, post, "post_adapter.", device)

    def close(self):
        self._static = self._projected_text = None
        if getattr(self,"_shared_core",None) is not None:
            self._shared_core.close()
            self._shared_core = None
        if getattr(self.cache,"bulk",None) is not None:
            self.cache.bulk.clear()
        if self._staging is not None:
            self._staging.clear()
            self._staging = None

    def _run_fitq(self, hidden, rope, ctx):
        from . import t8_fitq
        from .t8_layer_cache import identity
        core = self.files[0]
        if getattr(self.options,"fitq_residency","off")=="auto":
            from .t8_fitq_auto import trim
            trim(self.cache,self._staging)
        banks = getattr(self,"expert_banks",())
        opening = bool(banks and getattr(self,"int4_opening",False))
        retained = getattr(self.options,"int4_layers",()) if banks else ()
        native = retained
        priority = bool(banks and getattr(self.options,"int4_priority","off")!="off")
        observed = [] if banks and (retained or getattr(self.options,"int4_opening",0) or priority) else None
        dispatch = []
        if banks:
            from . import t8_hybrid
            if opening:
                native = t8_hybrid.INDICES
            t8_hybrid.plan(self.files[1:],self.cache,self.interrupt,self.options)
        release = t8_unmap.enabled(self.options,hidden.device)
        # Temporary experts must not occupy permanent prepared slots.
        layers = getattr(self._staging,"prepared",None) if release and self.cache and not opening else None
        from . import t8_win_maps
        shared = (nullcontext() if banks else self._shared_core.open()
                  if getattr(self,"_shared_core",None) is not None else t8_win_maps.core(core,profile=self.options.io_profile))
        with shared as common, ExitStack() as stack:
            reader_core = None
            if not banks:
                t8_fitq.cache_core(common,core,self.cache,self.interrupt,self.options)
                if self.options.ram_policy == "fitq_stream":
                    from . import t8_core_read
                    reader_core = stack.enter_context(t8_core_read.opened(common,core,self.cache))
            for i, path in enumerate(self.files[1:]):
                self.interrupt()
                trim_async_pool(hidden.device)
                main,expert = (t8_hybrid.pair(i,path,banks,native) if banks
                               else (core,path if path!=core else None))
                access = reader_core.at(i) if reader_core is not None else common
                pair = (main,expert) if expert is not None else main
                layer = layers.find(i,pair,self.cache,self.cfg,hidden.device) if layers is not None else None
                if layer is None:
                    if layers is not None:
                        source = identity(pair)
                    with torch.device("meta"):
                        layer = m.TransformerLayer(self.cfg, i)
                    primary = t8_win_maps.acquire(self._staging,main,release) if banks else nullcontext(access)
                    opener = t8_win_maps.acquire(self._staging,expert,release) if expert is not None else nullcontext()
                    with primary as f, opener as bank:
                        bulk = getattr(self.cache,"bulk",None)
                        if bulk is not None:
                            if banks:
                                bulk.fill(self.cache,main,f)
                            if bank is not None:
                                bulk.fill(self.cache,expert,bank)
                        if banks and i in native:
                            adapter=t8_hybrid.NativeLayer(f,main,hidden.device,release,temporary=i not in retained)
                        else:
                            reader = t8_hybrid.Layer if banks else t8_fitq.Layer
                            adapter = reader(f,main,hidden.device,bank,expert,release)
                        _load(f,layer,f"block.layers.{i}.",hidden.device,self.cache,source=main,fitq=adapter)
                        if priority and i in t8_hybrid.INDICES and i not in native:
                            t8_hybrid.attach_alternative(layer.mlp.moe_mlp,f,main,hidden.device,i)
                    del adapter, primary, opener, bank, f
                    if layers is not None:
                        layers.register(i,source,self.cache,self.cfg,hidden.device,layer)
                if observed is not None and i in t8_hybrid.INDICES:
                    moe=layer.mlp.moe_mlp
                    primary=moe.source_W_gate_up.fmt!="fitq2"
                    if primary!=(moe.source_W_down.fmt!="fitq2") or primary!=(i in native):
                        raise RuntimeError(f"Unexpected MAGI-2 expert source at layer {i}")
                    if primary:
                        observed.append(i)
                if getattr(layer,"_t8_file_rows",False) and self._staging is not None:
                    self._staging.unmapped_layers += 1
                _execute_layer(layer,i,hidden,rope,ctx,self.options,self.interrupt,self._staging)
                if priority and i in t8_hybrid.INDICES and i not in native:
                    summary=layer.mlp.moe_mlp._t8_assignments
                    dispatch.append(dict(index=i,**summary))
                    del layer.mlp.moe_mlp._t8_assignments
                del layer
                self.on_layer()
        if priority:
            if len(dispatch)+len(observed)!=36:
                raise RuntimeError("Incomplete MAGI-2 precision assignment")
            self.priority_history.append(dispatch)
        if observed is not None:
            self.int4_history.append(observed)
        if self.cache:
            if not opening:
                self.cache.frozen = True
            if self.cache.bulk is not None:
                self.cache.bulk.clear()
        # No repeated shard readahead for the shared core. A completed
        # session may retain the cached tensors while closing all mappings.
        self._disk_plan = ()

    def _run_layers(self, hidden, rope, ctx):
        if (getattr(self, "_staging", None) is not None
                and getattr(self._staging, "shards", None) is None
                and t8_unmap.enabled(self.options, hidden.device)):
            from .t8_win_maps import prepare
            prepare(self._staging, self.files, getattr(self, "expert_banks", ()),
                    self.cfg.moe_config.moe_layers, self.interrupt)
        if getattr(self, "fitq", False) or getattr(self,"expert_banks",()):
            return self._run_fitq(hidden,rope,ctx)
        layer_files = self.files[1:]
        warm_enabled = self.options.prefetch and hidden.is_cuda and supports_readahead(self.options.io_profile)
        workers = readahead_workers(hidden.device, self.cache) if warm_enabled else 1
        if self._disk_plan is None:
            step_ranges = [uncached_file_ranges(f) for f in layer_files] if warm_enabled else [[] for _ in layer_files]
            step_bytes = [sum(b - a for a, b in r) for r in step_ranges]
            total_bytes = sum(step_bytes)
            evict_uncached = bool(warm_enabled and total_bytes
                                  and total_bytes > max(0, _readahead_capacity() - _EVICT_RESERVE_BYTES))
            with ShardWarmer(warm_enabled and bool(total_bytes), workers=workers) as warmer:
                if step_ranges and step_ranges[0]:
                    warmer.schedule(layer_files[0], step_ranges[0], current_bytes=0)
                for i, file in enumerate(layer_files):
                    warmer.set_current(file, step_bytes[i])
                    if i + 1 < len(layer_files) and step_ranges[i + 1]:
                        warmer.schedule(layer_files[i + 1], step_ranges[i + 1], current_bytes=step_bytes[i])
                    run_layer(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt,
                              self.cache, staging=self._staging,
                              on_consumed=warmer.evict_consumed if evict_uncached else None)
                    # Avoid evicting an uncached tail if there is room for it.
                    fully_cached = (warm_enabled and not evict_uncached and self.cache is not None
                                    and not uncached_file_ranges(file, self.cache.tensors))
                    warmer.finish_layer(file, evict=evict_uncached or fully_cached)
                    self.on_layer()
            if self.cache:
                self.cache.frozen = True
                if getattr(self.cache,"bulk",None) is not None:
                    self.cache.bulk.clear()
            cached_keys = set(self.cache.tensors) if self.cache else None
            self._disk_plan = [
                (r, sum(b - a for a, b in r))
                for r in (uncached_file_ranges(f, cached_keys) for f in layer_files)
            ]
            return

        disk_indices = [i for i, (r, _) in enumerate(self._disk_plan) if r]
        total_disk = sum(b for _, b in self._disk_plan)
        evict_uncached = bool(warm_enabled and total_disk
                              and total_disk > max(0, _readahead_capacity() - _EVICT_RESERVE_BYTES))
        with ShardWarmer(warm_enabled and bool(disk_indices), workers=workers) as warmer:
            # Start warming the first uncached shard while cached layers execute.
            if disk_indices:
                u0 = disk_indices[0]
                warmer.schedule(layer_files[u0], self._disk_plan[u0][0], current_bytes=0)
            pos = 0
            for i, file in enumerate(layer_files):
                is_disk = pos < len(disk_indices) and disk_indices[pos] == i
                if is_disk:
                    warmer.set_current(file, self._disk_plan[i][1])
                if is_disk and pos + 1 < len(disk_indices):
                    u_next = disk_indices[pos + 1]
                    warmer.schedule(layer_files[u_next], self._disk_plan[u_next][0],
                                    current_bytes=self._disk_plan[i][1])
                run_layer(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt,
                          self.cache, staging=self._staging,
                          on_consumed=warmer.evict_consumed if (is_disk and evict_uncached) else None)
                if is_disk:
                    warmer.finish_layer(file, evict=evict_uncached)
                    pos += 1
                self.on_layer()

    @torch.inference_mode()
    def bind_sequence(self, seq, variants):
        """Bind only immutable, sample-local tensors. WeightSession never retains these."""
        variants, remainder = divmod(variants, seq.pack_factor if isinstance(seq, ClipGroup) else 1)
        if variants < 1 or remainder:
            raise ValueError("Non-integral MAGI-2 prompt group")
        if (self._static is not None and
                (self._static[-1] != variants or self._static[5] != seq.valid)):
            from .memory import trim_resized_batch
            trim_resized_batch(seq.coords.device)
        if variants > 1 and seq.valid != seq.total:
            raise ValueError("Packed attention requires unpadded single-device sequences")
        modality = seq.modality if variants == 1 else seq.modality.repeat(variants)
        ctx = m.ForwardContext(modality, seq.valid * variants)
        ctx.segment_rows = seq.total if variants > 1 else None
        ctx.video_rows = seq.V
        ctx.protected_prefix = getattr(seq, "protected_prefix", 0)
        clips = seq.clips if isinstance(seq,ClipGroup) else (seq,)
        ctx.nonvideo_rows = tuple(getattr(s,"nonvideo_rows",None) for s in clips)*variants
        if getattr(self.options,"projection_policy","packed") == "per_clip":
            ctx.sizes = t8_projections.Boundaries.build(ctx,clips,variants)
            ctx.text_sizes = [len(s.text) for s in clips]
        if isinstance(seq, ClipGroup):
            ctx.attention_regions = tuple((j * seq.total + start, length, video, prefix)
                                          for j in range(variants)
                                          for start, length, video, prefix in seq.attention_regions)
        self.segment_rows = ctx.segment_rows
        rope = self.pre.rope(seq.coords)
        if variants > 1:
            rope = rope.repeat(variants, 1)
        if self._static is None or self._static[2] is not seq.text:
            self._projected_text = None
        self._static = (ctx, rope, seq.text, seq.coords, seq.modality, seq.valid, variants)

    @torch.inference_mode()
    def __call__(self, x, text, coords, modality, time_features, valid):
        if self._static is not None:
            ctx, rope, bound_text, bound_coords, bound_mod, length, variants = self._static
            if (bound_text is not text or bound_coords is not coords or bound_mod is not modality
                    or valid != length or len(x) != len(modality) * variants):
                raise ValueError("Inputs do not match the bound MAGI-2 sequence")
        else:
            ctx = m.ForwardContext(modality, valid)
            rope = self.pre.rope(coords)
            variants = 1
        size = self.options.token_chunk
        hidden = x.new_empty(len(x), self.pre.width, dtype=torch.bfloat16)
        text_projection = None
        # Store the BF16 rows before the step-specific time channels overwrite
        # them. Cap this optimization for very large visual prompt embeddings.
        if (self._static is not None and self._projected_text is None and
                len(text) * self.pre.width * 2 <= 128 * 1024**2):
            emb = self.pre.text_embedder
            params = emb.weight.to(x.device), emb.bias.to(x.device)
            buf = hidden.new_empty(len(text), self.pre.width)
            lengths = getattr(ctx,"text_sizes",[len(text)])
            for block, target in zip(text.split(lengths),buf.split(lengths)):
                for src,dst in zip(block.split(size),target.split(size)):
                    dst.copy_(F.linear(src.float(), *params))
            self._projected_text = buf
            del params
        if variants > 1:
            if self._projected_text is None:
                text = text.repeat(variants, 1)
            if len(time_features) == len(modality):
                time_features = time_features.repeat(variants, 1)
        if len(time_features) != len(x):
            raise ValueError("Packed time features do not match the number of input tokens")
        p = 0
        for sl, kind, sizes in chunks(ctx.sizes, size):
            idx = ctx.perm[sl]
            n = sizes[m.TEXT]
            # Each token interval has one modality. Avoid nonzero() and
            # device synchronizations for the two empty modalities.
            if kind == m.TEXT and self._projected_text is not None:
                # Slices crossing seed boundaries wrap to the same prompt.
                dst = hidden[sl]
                offset = p % len(text)
                while len(dst):
                    part = self._projected_text[offset:offset + len(dst)]
                    dst[:len(part)].copy_(part)
                    dst = dst[len(part):]
                    offset = 0
            elif kind == m.TEXT:
                # The 480 MiB projection lives on the host. Transfer once
                # for all prompt chunks, then free it before the first block.
                if text_projection is None:
                    emb = self.pre.text_embedder
                    text_projection = emb.weight.to(x.device), emb.bias.to(x.device)
                hidden[sl] = F.linear(text[p:p+n].float(), *text_projection)
            else:
                emb = self.pre.video_embedder if kind == m.VIDEO else self.pre.audio_embedder
                hidden[sl] = emb(x[idx, :emb.in_features].float())
            hidden[sl, :time_features.shape[1]] = time_features[idx]
            p += n
        del text_projection
        self._run_layers(hidden, rope, ctx)
        out = x.new_zeros(len(x), self.post.out_dim)
        for sl, kind, _ in chunks(ctx.sizes, size):
            if kind == m.TEXT:
                continue
            linear = self.post.final_linear_video if kind == m.VIDEO else self.post.final_linear_audio
            normed = m.rms_norm(hidden[sl], None, [], 1e-6, torch.float32)
            out[ctx.perm[sl], :linear.out_features] = linear(normed).to(out.dtype)
        return out
