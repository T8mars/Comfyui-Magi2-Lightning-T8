"""Omit unselected ConvRot rows within one streamed expert batch.

Shape, group offsets and order stay unchanged. Only the direct reads shrink.
There are no output tokens for a skipped expert. The optional plan is used
only for the packed weight planes, never the row scales or shared tensors.
"""
from __future__ import annotations
import os


def window(options, approximate=False):
    """Debug override first, then clip-local settings. Default full mode keeps its launch order."""
    if (getattr(options,"io_profile",None) not in ("windows_nvme", "linux_pread")
            or not getattr(options,"prefetch",True)
            or os.getenv("MAGI2_T8_GATHER","1") == "0"):
        return "0"
    choice = getattr(options,"io_window","auto")
    default = {"standard":"0", "exact":"exact", "wide128":"128", "wide256":"256",
               "auto":"exact" if approximate else "0"}[choice]
    return os.getenv("MAGI2_T8_JOIN",default)


def runs(counts):
    """Return half-open runs of occupied rows; None means a normal read."""
    if not counts or 0 not in counts:
        return None
    out = []
    first = None
    for i, count in enumerate(counts):
        if count:
            if first is None:
                first = i
        elif first is not None:
            out.append((first, i))
            first = None
    if first is not None:
        out.append((first, len(counts)))
    if not out:
        return None
    return len(counts), tuple(out)


def read_windows(start, size, file_pos, data_start, nbytes, active):
    """Split a sector-aligned window without crossing either of its bounds.

    Safetensors payloads may start partway through a page. Each occupied
    range needs that page plus any padding at the end. A whole omitted
    expert separates successive runs, so reads cannot share an edge page.
    """
    full = [(start, size, file_pos)]
    if not active:
        return full
    rows, spans = active
    if rows <= 0 or not spans or nbytes % rows:
        return full
    stride = nbytes // rows
    lead = data_start - start
    if (stride < 4096 or stride % 4096 or not 0 <= lead < 4096 or
            size != nbytes + (4096 if lead else 0)):
        return full
    out = []
    last = -1
    for a, b in spans:
        if not last < a < b <= rows:
            return full
        left = a * stride
        width = (b - a) * stride + (4096 if lead else 0)
        out.append((start + left, width, file_pos + left))
        last = b
    return out


def transfer_runs(plan, active, shift, end, gap=256*1024):
    """Retain every scale and every routed row at its original device offset.

    Return None to request the default single DMA. The layout is allowed to
    contain sector padding or CPU tensors alongside already-resident banks.
    """
    if not active or end <= shift:
        return None
    rows, spans = active
    if (rows <= 0 or not spans or any(a < 0 or a >= b or b > rows for a,b in spans)
            or any(b > c for (_,b),(c,_) in zip(spans,spans[1:]))):
        return None
    regions = []
    for group in plan:
        for staged, pos, size, _, shape, _ in group:
            if not staged:
                continue
            if pos < shift or pos + size > end or size <= 0:
                return None
            if (len(shape) == 3 and shape[0] == rows and size % rows == 0
                    and size//rows >= 128*1024):
                stride = size//rows
                chosen = ((pos+a*stride,pos+b*stride) for a,b in spans)
            else:
                chosen = ((pos,pos+size),)
            for a,b in chosen:
                if regions and a < regions[-1][1]:
                    return None
                if regions and a - regions[-1][1] <= gap:
                    regions[-1] = (regions[-1][0], b)
                else:
                    regions.append((a,b))
    if not regions or sum(b-a for a,b in regions) >= (end-shift)*.87:
        return None
    return regions


def io_plan(schedule, limit, *, aligned=False):
    """Pack disjoint contiguous kernel batches into larger, strided disk windows.

    Unlike joining the launches, this preserves even the order in which partial
    floating point sums are added at the end of each kernel. The input is sorted
    by head and then by expert. Indices are global in the expert bank.
    """
    if not 1 <= limit <= 256:
        raise ValueError("Invalid MAGI-2 expert read window")
    windows = []
    groups = []
    for row in schedule:
        head, lo, hi, lengths, begin, end = row
        if hi <= lo or hi-lo > limit or hi-lo != len(lengths):
            raise ValueError("Invalid MAGI-2 expert interval")
        if (windows and windows[-1][0] == head and hi-windows[-1][1] <= limit
                and (not aligned or windows[-1][1]//limit == (hi-1)//limit)):
            _, start, stop, counts, first, last = windows[-1]
            if lo < stop or begin != last:
                raise ValueError("Unordered MAGI-2 expert interval")
            counts.extend([0]*(lo-stop))
            counts.extend(lengths)
            windows[-1] = head,start,hi,counts,first,end
            groups[-1].append((lo-start,hi-start))
        else:
            windows.append((head,lo,hi,list(lengths),begin,end))
            groups.append([(0,hi-lo)])
    return windows, groups


def io_batches(reader, schedule, limit):
    """Read a merged window once. Return the same views as independent reads."""
    windows, groups = io_plan(schedule,limit,aligned=bool(getattr(reader,"_early",None)))
    reader.set_routes(windows)
    spans = [(a,b) for _,a,b,_,_,_ in windows]
    for offsets, (gate,down) in zip(groups,reader.batches(spans),strict=True):
        if len(offsets) == 1:
            yield gate,down
        else:
            for a,b in offsets:
                yield [p[a:b] for p in gate], [p[a:b] for p in down]
        del gate,down
