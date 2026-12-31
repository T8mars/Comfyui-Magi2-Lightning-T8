# SPDX-License-Identifier: Apache-2.0
"""Opt-in split of the existing host budget between streamed core and exact FITQ experts."""
from __future__ import annotations
import os
from contextlib import contextmanager

GIB=1024**3
CORE_FLOOR=4*GIB
ROWS=4096
HEAD=256

def supported(cache, options):
    return (getattr(options,"fitq_residency","off") in ("heads","frequency","auto")
            and getattr(options,"ram_policy","")=="fitq_stream"
            and getattr(options,"io_profile","") in ("windows_nvme","linux_pread")
            and getattr(options,"expert_policy","")=="full"
            and getattr(options,"prefetch",False)
            and not getattr(options,"expert_banks",())
            and (getattr(cache,"direct_cache",False) or getattr(cache,"fitq_pread",False))
            and cache.device.type=="cuda"
            and not cache.frozen and not cache.row_layers
            and os.getenv("MAGI2_T8_HOT_ROWS","1")=="1"
            and os.getenv("MAGI2_T8_GATHER","1")!="0"
            and not os.getenv("MAGI2_T8_PACK_DIR"))

@contextmanager
def core_budget(cache, options, source=None):
    """Keep the normal low-RAM core window. Return unspent RAM for scales and MoE.

    The 4 GiB is part of the original budget. The ordinary host and VRAM
    availability checks still apply to every allocation. Never pin this pool.
    """
    eligible=supported(cache,options)
    mode=getattr(options,"fitq_residency","off")
    if eligible and mode=="auto":
        from .t8_fitq_auto import admit
        admit(cache)
        mode="heads"
    withheld=max(0,cache.remaining-CORE_FLOOR) if eligible else 0
    # The resident experts require up to 2.53125 GiB of auxiliary scales
    # when none are placed on the GPU. Do not disturb smaller configurations.
    if withheld<3*GIB:
        yield
        return
    from .t8_fitq_capacity import cap_holdback
    withheld=cap_holdback(cache,source,withheld)
    cache.remaining-=withheld
    cache.fitq_resident_policy=mode
    cache.fitq_row_holdback=withheld
    try:
        yield
    finally:
        cache.remaining+=withheld

def front_rows(schedule,capacity,exclude=()):
    """Cache whole leading heads, followed by the routed prefix of the next head.

    A slot is valid only after Pending.complete() has stored both byte planes.
    Unselected edge rows can be filled on a later step if they first become active.
    """
    if not 0<capacity<=ROWS:
        raise ValueError("Invalid resident expert capacity")
    counts=[0]*ROWS
    last=0
    for h,lo,hi,sizes,_,_ in schedule:
        if not 0<=h<16 or not h*HEAD<=lo<hi<=(h+1)*HEAD or lo<last or hi-lo!=len(sizes):
            raise ValueError("Invalid resident expert window")
        counts[lo:hi]=sizes
        last=hi
    forbidden=set(exclude)
    # Reserve full heads only when present in this request. Never count an
    # excluded replica towards residency or issue new reads for that replica.
    out=[]
    for base in range(0,ROWS,HEAD):
        indices=[j for j in range(base,base+HEAD) if j not in forbidden]
        active=[j for j in indices if counts[j]>0]
        if not active:continue
        room=capacity-len(out)
        if room<=0:break
        out.extend(indices if len(indices)<=room else active[:room])
    return out

def complete_prefix(selected):
    """End of the contiguous run covered by cache slots, irrespective of validity."""
    end=0
    for j in selected:
        if j!=end:break
        end+=1
    return end

def report(cache):
    mode=getattr(cache,"fitq_resident_policy","off")
    result=dict(fitq_residency_active=mode,fitq_row_holdback=getattr(cache,"fitq_row_holdback",0))
    result.update(getattr(cache,"fitq_auto_info",{}))
    if getattr(cache,"fitq_cache_backend",None):
        result["fitq_cache_backend"] = cache.fitq_cache_backend
    if getattr(cache,"fitq_cache_reason",None):
        result["fitq_cache_reason"] = cache.fitq_cache_reason
    elif mode=="off" and result.get("fitq_auto_limit_bytes",7*GIB)<7*GIB:
        result["fitq_cache_reason"] = "权重缓存上限不足 7 GiB，优先保留主干"
    if mode=="off":return result
    layers=list(cache.row_layers.values())
    ready=used=capacity=0
    for rows in layers:
        a,b=rows.saved.values()
        ready+=len(a&b)
        used+=sum(len(indices)*width for width,indices in rows.saved.items())
        capacity+=rows.size
    return dict(result,fitq_row_layers=len(layers),fitq_row_capacity_bytes=capacity,
                fitq_row_ready_bytes=used,fitq_row_ready=ready,
                fitq_complete_layers=sum(all(len(ind)==ROWS for ind in row.saved.values())for row in layers))
