"""Limit private view sizes for the FITQ core and Windows layer shards.

A private whole-file view survives whenever even one small weight outlives
the reader. Keep safetensors responsible for opening and validating the
container. Use its positional reads for small values, and ordinary private,
writable, allocation-granularity-aligned views for large tensors. PyTorch
retains the individual mmap object for as long as any tensor view lives.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import inspect
import math
import mmap
import os
from pathlib import Path
import sys

import torch
from safetensors import safe_open

_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I32": torch.int32,
           "U8": torch.uint8, "I8": torch.int8, "F16": torch.float16}
_MIN_MAP = 1024**2


def _accepts_backend(opener):
    # Older safetensors exposes a signature without the backend keyword.
    # Avoid one failed Python call per shard. Unknown signatures still use
    # the existing guarded probe so wrappers can opt into positional reads.
    try:
        params = inspect.signature(opener).parameters
    except (TypeError, ValueError):
        return True
    return "backend" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


_HAS_BACKEND = _accepts_backend(safe_open)


def _identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def enabled(profile="system"):
    """Always on Windows. On Linux only for the direct reader.

    Its staged core loads need exact tensor offsets, which a plain safetensors
    handle does not expose. Other Linux profiles keep safetensors' own mapping.
    """
    from . import t8_posix_io
    return ((sys.platform == "win32" or (profile == "windows_nvme" and t8_posix_io.enabled()))
            and os.getenv("MAGI2_T8_BOUNDED_MAPS", "1") == "1")


def _open(path, use_pread):
    if use_pread:
        if enabled() and Path(path).name == "core.safetensors":
            from .t8_pinned_core import try_open
            bounded = try_open(path)
            if bounded is not None:
                return bounded, True
        if _HAS_BACKEND:
            try:
                return safe_open(path, framework="pt", device="cpu", backend="pread"), True
            except TypeError as exc:
                if "backend" not in str(exc):
                    raise
    # Older versions implement the normal CPU path without a backend option.
    return safe_open(path, framework="pt", device="cpu"), False


def header(path):
    """Inspect a header without committing a private view of the payload."""
    return _open(path, enabled())[0]


def _stamp(path):
    """Pin the bytes relevant to header validation, even if mtime is restored."""
    import hashlib
    with path.open("rb") as f:
        initial=_identity(os.fstat(f.fileno()))
        raw=f.read(8)
        if len(raw)!=8:
            raise ValueError("Truncated MAGI-2 tensor header")
        amount=int.from_bytes(raw,"little")
        if amount<2 or amount>min(100000000,initial[2]-8):
            raise ValueError("Invalid MAGI-2 tensor header size")
        buf=f.read(amount)
        if len(buf)!=amount or initial!=_identity(os.fstat(f.fileno())):
            raise OSError("MAGI-2 header changed during inspection")
    return initial,hashlib.sha256(raw+buf).digest()


@lru_cache(maxsize=96)
def _checked_header(path,stamp):
    with header(path) as handle:
        result=tuple((handle.metadata()or {}).items()),len(handle.keys())
    if stamp!=_stamp(path):
        raise OSError("MAGI-2 header changed during inspection")
    return result


def header_info(path):
    """Only reuse a safetensors-validated metadata summary, never any weights."""
    if not enabled():
        with header(path) as handle:
            return handle.metadata()or {},len(handle.keys())
    path=Path(path).absolute()
    tags,count=_checked_header(path,_stamp(path))
    return dict(tags),count


class _Slices:
    streaming = False

    def __init__(self, handle, file, offsets):
        self._handle, self._file, self._offsets = handle, file, offsets

    def keys(self):
        return self._handle.keys()

    def metadata(self):
        return self._handle.metadata()

    def get_slice(self, key):
        return self._handle.get_slice(key)

    def tensor_spec(self, key):
        start, stop = self._offsets[key]
        info = self._handle.get_slice(key)
        dtype = _DTYPES.get(info.get_dtype())
        if dtype is None:
            return None
        shape = tuple(info.get_shape())
        elements = math.prod(shape)
        width = torch.empty((), device="meta", dtype=dtype).element_size()
        if elements < 0 or start < 0 or stop - start != elements*width:
            raise ValueError(f"Invalid mapped tensor byte range for {key}")
        return dtype, shape, width, elements

    def get_tensor(self, key):
        region = self._offsets.get(key)
        if region is None or region[1] - region[0] < _MIN_MAP:
            return self._handle.get_tensor(key)
        start, stop = region
        spec = self.tensor_spec(key)
        if spec is None:
            return self._handle.get_tensor(key)
        dtype, shape, width, elements = spec
        aligned = start - start % mmap.ALLOCATIONGRANULARITY
        # ACCESS_READ would expose a read-only buffer to mutable torch tensors.
        # ACCESS_COPY makes any write private and never changes the model file.
        buf = mmap.mmap(self._file.fileno(), stop-aligned, access=mmap.ACCESS_COPY, offset=aligned)
        # Metadata blobs may have an odd length. Construct storage at the
        # byte address directly, without widening a sliced uint8 tensor.
        return torch.frombuffer(buf, dtype=dtype, count=elements, offset=start-aligned).view(shape)


@contextmanager
def core(path, *, active=True, profile="system"):
    """Stream the core only. Routed expert reads retain their own staging path."""
    if not active or not enabled(profile):
        with safe_open(path, framework="pt", device="cpu") as handle:
            yield handle
        return
    from .weights import _tensor_offsets
    path = Path(path)
    initial = path.stat()
    raw, positional = _open(path, True)
    with raw as handle:
        if not positional and sys.platform == "win32":
            # A legacy reader charges the whole file to the process there.
            # Elsewhere its mapping is lazy and costs address space only.
            yield handle
            return
        with path.open("rb", buffering=0) as file:
            offsets = _tensor_offsets(str(path), initial.st_size, initial.st_mtime_ns)
            if (_identity(os.fstat(file.fileno())) != _identity(initial)
                    or _identity(path.stat()) != _identity(initial)):
                raise OSError("MAGI-2 file changed while opening the model")
            if hasattr(handle, "offsets") and isinstance(handle.offsets, dict) and offsets != handle.offsets:
                raise ValueError("FITQ core offsets changed during header validation")
            if not offsets or set(offsets) != set(handle.keys()):
                raise ValueError("Incomplete MAGI-2 tensor offsets")
            yield _Slices(handle, file, offsets)


@contextmanager
def layer(path, *, active=True):
    """Only mark shards that the caller will consume by direct row reads."""
    with core(path,active=active,profile="windows_nvme") as handle:
        if isinstance(handle,_Slices):
            handle.streaming=True
            handle.stat=os.fstat(handle._file.fileno())
        yield handle


def direct(handle, key, source, owner, count):
    """Construct a real file-backed row descriptor without mapping the bank.

    A cache hit or a planned cache allocation must still be honored. The
    non-cache path otherwise maps up to 4 GiB solely to inspect its shape.
    """
    if not isinstance(handle,_Slices) or not handle.streaming or source is None:
        return None
    if owner is not None:
        if key in owner.tensors or owner.ram_codec:
            return None
        if not owner.frozen:
            if (not owner.row_limit or not key.endswith((".moe_mlp.W_gate_up.weight",
                    ".moe_mlp.W_down.weight")) or owner._gpu_keys is None or key in owner._gpu_keys):
                return None
    if Path(handle._file.name)!=Path(source):
        raise ValueError("Unexpected expert source file")
    info=handle.tensor_spec(key)
    if info is None:
        return None
    dtype,shape,width,elements=info
    if count<=0 or not shape or shape[0]!=count or elements<=0:
        return None
    start,stop=handle._offsets[key]
    if stop>handle.stat.st_size:
        raise ValueError("Truncated MAGI-2 expert data")
    from .t8_unmap import FileRows
    return FileRows(str(source),_identity(handle.stat),start,elements//count*width,
                    torch.Size(shape),dtype,width)


class SharedCore:
    """Reuse the validated FITQ header only within a single model lifetime.

    On Windows even backend="pread" may create a full-size temporary
    mapping at safe_open time. Do this while preparing the model instead
    of repeating it at the high-memory end of every denoising step.
    """
    def __init__(self,path,profile="system"):
        self.path=Path(path)
        self.profile=profile
        self.pending=None
        self.current=None
        self.stamp=None
        self.closed=False

    @contextmanager
    def open(self):
        if self.closed:
            raise RuntimeError("Closed MAGI-2 core")
        if self.current is None:
            pending=core(self.path,profile=self.profile)
            handle=pending.__enter__()
            if not isinstance(handle,_Slices):
                try:
                    yield handle
                finally:
                    pending.__exit__(None,None,None)
                return
            self.pending,self.current=pending,handle
            self.stamp=_identity(os.fstat(handle._file.fileno()))
        try:
            if self.stamp!=_identity(self.path.stat()):
                raise OSError("MAGI-2 core changed during sampling")
            yield self.current
        except BaseException:
            self.close()
            raise

    def close(self):
        self.closed=True
        pending,self.pending=self.pending,None
        self.current=None
        if pending is not None:
            pending.__exit__(None,None,None)


def _private_bytes():
    import psutil
    try:
        return getattr(psutil.Process().memory_info(), "private", None)
    except (psutil.Error, OSError):
        return None


class SharedLayers:
    """Reuse validated positional handles until the transformer closes.

    Opening a fresh reader temporarily charges a full shard on some Windows
    builds. Do it before the optional caches fill. Never pin a legacy mmap
    reader on Windows or keep handles in a cross-prompt weight session.
    """
    def __init__(self, paths, interrupt):
        from contextlib import ExitStack
        self.handles = {}
        self.hits = 0
        self.closed = False
        self._stack = ExitStack()
        initial = _private_bytes()
        try:
            for path in dict.fromkeys(map(Path, paths)):
                interrupt()
                before = _stamp(path)
                item = self._stack.enter_context(layer(path))
                current = _private_bytes()
                if (not isinstance(item, _Slices) or
                        (initial is not None and current is not None and current > initial + 256*1024**2)):
                    # A backend that accepts the keyword but still holds
                    # a whole-file private view must never accumulate them.
                    self.close()
                    return
                if before != _stamp(path) or before[0] != _identity(item.stat):
                    raise OSError("MAGI-2 shard changed while opening")
                self.handles[path] = (before, item)
        except BaseException:
            self.close()
            raise

    @contextmanager
    def open(self, path):
        if self.closed:
            raise RuntimeError("Closed MAGI-2 shard group")
        path = Path(path)
        stamp, handle = self.handles[path]
        if _stamp(path) != stamp:
            raise OSError("MAGI-2 shard changed during sampling")
        self.hits += 1
        yield handle

    def close(self):
        self.closed = True
        self.handles.clear()
        self._stack.close()


def prepare(staging, files, banks, indices, interrupt):
    """At most 36 primary and 36 optional banks, or one set for FITQ."""
    if staging is None or getattr(staging, "shards", None) is not None:
        return
    staging.shards = False
    if (not enabled(getattr(staging, "io_profile", "system"))
            or os.getenv("MAGI2_T8_SHARD_HANDLES", "1") != "1"):
        return
    paths = [files[i+1] for i in indices] + list(banks)
    if not paths or len(paths) > 72:
        return
    try:
        group = SharedLayers(paths, interrupt)
    except OSError as exc:
        # Hosts with very low file handle limits can still open shards serially.
        import errno
        if exc.errno not in (errno.EMFILE, errno.ENFILE) and getattr(exc, "winerror", None) != 4:
            raise
        return
    if not group.closed:
        staging.shards = group


def acquire(staging, path, active=True):
    group = getattr(staging, "shards", None)
    if active and group and Path(path) in group.handles:
        return group.open(path)
    return layer(path, active=active)
