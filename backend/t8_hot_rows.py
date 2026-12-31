"""Use the first real routing pass to populate a fixed-size, row-level RAM cache.

A selected expert always comes from the original aligned read. No additional
disk read, precision change, or modification of the safetensors file is needed.
The ranking is used only to decide what to retain for future passes.
"""
from __future__ import annotations

import heapq
import logging
import os
from bisect import bisect_right
from concurrent.futures import wait
from contextlib import contextmanager
import torch

from .t8_gather import runs

log = logging.getLogger(__name__)
GATE = 1024**2
DOWN = GATE // 2
STRIDE = GATE + DOWN
PARALLEL = 4 * 1024**2


def row_budget(entries, gpu, remaining, rotate=False):
    """Leave room for planned nonexpert tensors and scales throughout the model."""
    unplaced = [(rank, key, size) for rank,key,size in entries if key not in gpu]
    reserve = sum(size for rank, _, size in unplaced if rank < 2)
    layers = sum(1 for rank, key, size in unplaced
                 if rank == 2 and size == 4096*GATE and key.endswith(".W_gate_up.weight"))
    if not layers:
        return 0
    ratio = max(0,remaining-reserve) // (STRIDE * (layers + int(rotate)))
    return min(4096,ratio)


def frequencies(schedule):
    """Per-expert counts for unfiltered streaming, including zero-length gaps."""
    counts = [0]*4096
    for _,lo,hi,lengths,_,_ in schedule:
        if hi-lo != len(lengths) or not 0<=lo<=hi<=4096:
            raise ValueError("Unexpected expert range in MAGI-2 RAM cache")
        counts[lo:hi] = lengths
    return counts


def choose(schedule, capacity, exclude=(), priority=None):
    """Capture frequent experts in original storage order, without duplicates."""
    counts = {}
    for h, lo, hi, lengths, begin, end in schedule:
        if hi-lo != len(lengths) or lo < 0 or hi > 4096:
            raise ValueError("Unexpected expert range in MAGI-2 RAM cache")
        for j, count in enumerate(lengths,lo):
            if count and j not in exclude:
                counts[j] = count
    width = os.getenv("MAGI2_T8_ROW_BLOCK","1")
    if priority is None and width in ("2","4","8","16","32","64"):
        from .t8_row_blocks import rank as contiguous
        return contiguous(counts,capacity,int(width))
    rank = counts.get if priority is None else priority.__getitem__
    return sorted(heapq.nlargest(capacity,counts,key=rank))


class Rows:
    """Partial payloads only. Scale tensors retain their original caching plan."""
    def __init__(self, selected, offsets, identity, *, strides=(GATE,DOWN), pool=None):
        self.table = {index:slot for slot,index in enumerate(selected)}
        self.offsets = dict(zip(strides, offsets))
        self.identity = identity
        self.buffers = {}
        self.rotation = None
        self.device_rows = None
        if pool is not None:
            from .t8_row_pool import Rotation
            self.rotation = Rotation(pool,self)
        else:
            self.buffers = {stride:torch.empty(len(selected)*stride, device="cpu",dtype=torch.uint8)
                            for stride in strides}
        self.saved = {stride:set() for stride in strides}
        self.size = len(selected)*sum(strides)

    def view(self,width):
        if self.rotation is not None:
            return self.rotation.pool.pages[width]
        return memoryview(self.buffers[width].numpy())

    def matches(self, payload, first, count, stride):
        return self.offsets.get(stride) == payload - first*stride

    def plan(self, identity, payload, first, count, stride, active):
        """Return the missing row runs and CPU transfers for a staged interval."""
        if self.identity != identity or not self.matches(payload,first,count,stride):
            return None
        if active:
            if active[0] != count:
                return None
            ranges = active[1]
        else:
            ranges = ((0,count),)
        saved = self.saved[stride]
        new, hit = [], []
        device_new,device_hit = [],[]
        resident = self.device_rows
        disk = [0]*count
        for start,stop in ranges:
            for j in range(start,stop):
                index = first+j
                if resident is not None and index in resident.table:
                    slot=resident.table[index]
                    if index in resident.saved[stride]:
                        device_hit.append((j,slot))
                    else:
                        device_new.append((j,slot))
                        disk[j]=1
                    continue
                slot = self.table.get(index)
                if slot is not None and index in saved:
                    hit.append((j,slot))
                else:
                    if slot is not None:
                        new.append((j,slot))
                    disk[j] = 1
        if not new and not hit and not device_new and not device_hit:
            return None
        job=Pending(self,first,stride, (runs(disk) if any(disk) else False), new,hit)
        job.device_new,job.device_hit=device_new,device_hit
        return job


def intervals(points):
    """Merge adjacent equal-layout row copies."""
    i = 0
    while i < len(points):
        j = i+1
        a,b = points[i]
        while j<len(points) and points[j] == (a+j-i,b+j-i):
            j += 1
        yield a,b,j-i
        i = j


def _copy(dst, src, moves, pool=None, workers=1):
    """Copy disjoint (destination, source, size) byte ranges with the GIL released.

    A cached batch moves several GB per step. Assigning memoryviews would hold
    the GIL for all of it and stall the thread which launches the GPU kernels.
    The first pass also touches new pages of the row cache, which scales with
    the number of threads. Every copy retires before returning or raising.
    """
    import numpy as np
    moves = [m for m in moves if m[2]]
    if not moves:
        return
    total = sum(n for _,_,n in moves)
    # Slice first. A rotating cache resolves each interval to its own slab.
    pairs = [[np.frombuffer(data[i:i+n], dtype=np.uint8) for data,i in ((dst,a),(src,b))]
             for a,b,n in moves]
    if pool is None or workers <= 1 or total < PARALLEL:
        for left,right in pairs:
            np.copyto(left, right)
        return
    chunk = max(PARALLEL//4, ((total+workers-1)//workers + 4095) & ~4095)
    jobs = []
    try:
        for left,right in pairs:
            for i in range(0,len(left),chunk):
                jobs.append(pool.submit(np.copyto, left[i:i+chunk], right[i:i+chunk]))
    finally:
        wait(jobs)
    for job in jobs:
        job.result()


class Pending:
    def __init__(self, rows, first, stride, missing, new, hit):
        self.rows,self.first = rows,first
        self.stride,self.missing = stride,missing
        self.new,self.hit = new,hit
        self.device_new,self.device_hit = (),()

    def copy_middle(self, view):
        width = self.stride
        ram = self.rows.view(width)
        _copy(view,ram,[(a*width+4096,b*width+4096,n*width-8192) for a,b,n in intervals(self.hit)])

    def complete(self, view, *, middle=False, defer=False, pool=None, workers=1):
        """Run after I/O, since the last sector of a read can overlap a cached row."""
        width = self.stride
        ram = self.rows.view(width)
        hits = [(a*width,b*width,n*width) for a,b,n in intervals(self.hit)]
        if middle:
            # Read windows on either side can overlap a partial edge page.
            hits = [edge for a,b,n in hits for edge in ((a,b,4096),(a+n-4096,b+n-4096,4096))]
        _copy(view,ram,hits,pool,workers)
        if not defer:
            _copy(ram,view,[(b*width,a*width,n*width) for a,b,n in intervals(self.new)],pool,workers)
            self.publish()
        return len(self.new)*width,len(self.hit)*width

    def publish(self):
        self.rows.saved[self.stride].update(self.first+a for a,_ in self.new)

    def populate(self, view):
        """Read a stable slab concurrently with H2D. Never update validity here."""
        width = self.stride
        _copy(self.rows.view(width),view,[(b*width,a*width,n*width) for a,b,n in intervals(self.new)])


class FillQueue:
    """Two producer-owned fences, one per pinned slot.

    Retire a slot before staging any write into it. Retire overlapping ranges
    before planning another request even if that request uses the other slot.
    A cache miss during error recovery always reads from the original file.
    """
    def __init__(self):
        self.pending = [[], []]

    def submit(self, pool, slot, job, view):
        if job.new:
            self.pending[slot].append((job,pool.submit(job.populate,view)))

    def retire(self, slot):
        tasks, self.pending[slot] = self.pending[slot], []
        for job, done in tasks:
            try:
                done.result()
            except Exception as exc:
                # A failed or cancelled fill stays invalid. The read into the
                # original staging slot already succeeded and remains valid.
                log.warning("Skipped MAGI-2 expert RAM fill: %s",exc)
            else:
                job.publish()

    def fence(self, slot, rows):
        self.retire(slot)
        if rows is None:
            return
        bank, first = rows
        # The normal schedule is strictly ascending. An overlapping or
        # rewound schedule must wait for all affected publications.
        if any(job.rows is bank and job.first+job.new[-1][0]>=first
               for job, _ in self.pending[slot^1]):
            self.retire(slot^1)

    def drain(self):
        self.retire(0)
        self.retire(1)


def disjoint(transfers, windows):
    """True only if every cached interior is outside all pending disk writes."""
    ends = []
    for start,size,_ in windows:
        if size <= 0 or start < (ends[-1] if ends else 0):
            return False
        ends.append(start+size)
    for job,pos,total in transfers:
        width = job.stride
        if width <= 8192:
            return False
        for a,_,n in intervals(job.hit):
            if a < 0 or (a+n)*width > total:
                return False
            i = bisect_right(ends,pos+a*width+4096)
            if i < len(windows) and windows[i][0] < pos+(a+n)*width-4096:
                return False
    return True


@contextmanager
def overlap(pool, view, transfers, windows):
    """Retire every RAM copy before fallback or release of the pinned slab."""
    futures = []
    try:
        if (pool and windows and any(job.hit for job,_,_ in transfers)
                and disjoint(transfers,windows)):
            for job,pos,n in transfers:
                if job.hit:
                    futures.append(pool.submit(job.copy_middle,view[pos:pos+n]))
        yield bool(futures)
        for f in futures:
            f.result()
    finally:
        for f in futures:
            if not f.cancel():
                f.exception()


def attach(gate,down,schedule,headroom,*,exclude=(),priority=None):
    owner = getattr(gate,"row_owner",None)
    if (not owner or not owner.row_limit or owner is not getattr(down,"row_owner",None)
            or not gate._file_parts or not down._file_parts):
        return
    left,right = gate._file_parts[0],down._file_parts[0]
    if (not left or not right or left[0]!=right[0] or left[2]!=GATE or right[2]!=DOWN
            or gate.shape[0]!=4096 or down.shape[0]!=4096):
        return
    key = left[0]
    if priority is not None and len(priority)!=4096:
        priority = None
    if key in owner.row_layers:
        rows = owner.row_layers[key]
        # After scan one, the full-tensor plan and allocation are frozen.
        # Rotation reuses the existing spare slots and leaves both unchanged.
        if rows.rotation and priority is not None:
            if rows.device_rows is not None:
                exclude=set(exclude).union(rows.device_rows.table)
            rows.rotation.begin(rows, choose(schedule,rows.rotation.count,exclude,priority))
        return rows
    if owner.frozen:
        return
    allowed = min(owner.row_limit, owner.remaining//STRIDE, headroom()//STRIDE)
    if allowed < 1:
        return
    st = gate._source_stat
    identity = (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
    try:
        extra = getattr(owner,"device_row_limit",0)
        candidates = choose(schedule,extra,exclude,priority) if extra else ()
        if candidates:
            reserved=set(exclude).union(candidates)
            selected = choose(schedule,allowed,reserved,priority)
            if not selected:
                selected,candidates=candidates[:allowed],()
        else:
            selected = choose(schedule,allowed,exclude,priority)
        if not selected:
            return
        # A mixed model uses separate rotation pools for each byte stride.
        # A legacy INT4-only model owns a single pool.
        pools=getattr(owner,"row_pool",None)
        pool=pools.get((GATE,DOWN)) if isinstance(pools,dict) else pools
        if (priority is not None and getattr(owner,"rotate_rows",False)
                and pool is None and min(headroom(),owner.remaining) >= (len(selected)+owner.row_limit)*STRIDE):
            from .t8_row_pool import Pool
            pool = Pool(owner.row_limit,(GATE,DOWN))
            if isinstance(pools,dict):
                pools[GATE,DOWN]=pool
            else:
                owner.row_pool=pool
            owner.remaining -= pool.extra_bytes
            owner.ram_used += pool.extra_bytes
        rows = Rows(selected,(left[1],right[1]),identity,pool=pool if priority is not None else None)
    except (RuntimeError,MemoryError,ValueError) as exc:
        log.warning("Stopping MAGI-2 row cache growth: %s",exc)
        owner.row_limit = 0
        return
    if candidates:
        from .t8_device_rows import allocate
        rows.device_rows=allocate(owner,candidates,(GATE,DOWN))
    owner.row_layers[key] = rows
    owner.remaining -= rows.size
    owner.ram_used += rows.size
    return rows
