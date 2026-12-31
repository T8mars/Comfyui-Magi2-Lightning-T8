"""Read-only Windows overlapped I/O into an existing, sector-aligned slab.

One BankReader staging worker owns each handle. All reads retire before
returning to the worker, including on errors, so a retry can reuse the slab.
"""
from __future__ import annotations

from collections import deque
import ctypes
import errno
import os
import sys
from functools import lru_cache
from pathlib import Path


if os.name == "nt":
    from ctypes import wintypes as wt
    import msvcrt

    from .t8_direct import (
        _close_handle, _create_file, _FILE_FLAG_NO_BUFFERING, _FILE_SHARE_READ_WRITE_DELETE,
        _GENERIC_READ, _INVALID_HANDLE, _OPEN_EXISTING,
    )

    _OVERLAPPED = 0x40000000
    _IO_PENDING = 997

    class _Request(ctypes.Structure):
        _fields_ = [
            ("internal", ctypes.c_size_t), ("internal_high", ctypes.c_size_t),
            ("offset", wt.DWORD), ("offset_high", wt.DWORD), ("event", wt.HANDLE),
        ]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _request_ptr = ctypes.POINTER(_Request)
    _count_ptr = ctypes.POINTER(wt.DWORD)
    _event = _kernel.CreateEventW
    _event.argtypes = (wt.LPVOID, wt.BOOL, wt.BOOL, wt.LPCWSTR)
    _event.restype = wt.HANDLE
    _read = _kernel.ReadFile
    _read.argtypes = (wt.HANDLE, wt.LPVOID, wt.DWORD, _count_ptr, _request_ptr)
    _read.restype = wt.BOOL
    _wait = _kernel.GetOverlappedResult
    _wait.argtypes = (wt.HANDLE, _request_ptr, _count_ptr, wt.BOOL)
    _wait.restype = wt.BOOL
    _cancel = _kernel.CancelIoEx
    _cancel.argtypes = (wt.HANDLE, _request_ptr)
    _cancel.restype = wt.BOOL


@lru_cache(maxsize=1)
def _native_reader():
    """Optional local, manually built worker. Loading it never triggers a build."""
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    path = Path(__file__).resolve().parents[1]/"native"/"magi2_t8_win_io.dll"
    if not path.is_file():
        return None
    try:
        read = ctypes.CDLL(str(path)).t8_read_windows_v1
        read.restype = wt.DWORD
        read.argtypes = [wt.HANDLE, wt.LPVOID, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
                         wt.DWORD, wt.DWORD, ctypes.POINTER(wt.HANDLE), wt.DWORD]
        return read
    except (OSError,AttributeError):
        return None


class OverlappedFile:
    """A single file descriptor and eight reusable request events, no data buffers."""

    def __init__(self, path):
        if os.name != "nt":
            raise OSError(errno.ENOTSUP, "Overlapped shard reads require Windows")
        self._slots = []
        self._native = _native_reader() if os.getenv("MAGI2_T8_NATIVE_IO","0") == "1" else None
        self.native_calls = 0
        self._events = None
        self.fd = None
        self.handle = _create_file(
            os.fsdecode(path), _GENERIC_READ, _FILE_SHARE_READ_WRITE_DELETE,
            None, _OPEN_EXISTING, _FILE_FLAG_NO_BUFFERING | _OVERLAPPED, None,
        )
        if self.handle == _INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            # Ownership passes to this fd on success. Only fstat and close
            # use the CRT. The read offsets are always explicit 64-bit values.
            self.fd = msvcrt.open_osfhandle(self.handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
        except BaseException:
            _close_handle(self.handle)
            raise
        try:
            for _ in range(8):
                slot = _Request()
                self._slots.append(slot)
                slot.event = _event(None, True, False, None)
                if not slot.event:
                    raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.close()
            raise

    def close(self):
        self._events = None
        for slot in self._slots:
            if slot.event:
                _close_handle(slot.event)
        self._slots.clear()
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)

    def read_many(self, view, spans, chunk):
        """Read (destination byte offset, byte count, file offset) spans in order."""
        if self.fd is None:
            raise OSError(errno.EBADF, "Closed overlapped shard")
        if not (4096 <= chunk <= 32 * 1024**2 and not chunk % 4096):
            raise ValueError("Invalid Windows request size")
        if view.readonly or not view.c_contiguous or view.itemsize != 1 or not view.nbytes:
            raise ValueError("Expected writable contiguous bytes")
        owner = ctypes.c_ubyte.from_buffer(view)
        address = ctypes.addressof(owner)
        end = 0
        for dst, size, offset in spans:
            if (dst < end or size <= 0 or offset < 0 or dst + size > view.nbytes
                    or (address | dst | size | offset) & 4095 or offset + size >= 2**63):
                raise ValueError("Overlapping, out-of-range or unaligned Windows reads")
            end = dst + size

        if self._native is not None and spans and len(spans) <= 65536:
            # Keep ReadFile, slot turnover, and cancellation in one call with
            # the GIL released. Strong local references keep all buffers alive.
            depth = len(self._slots)
            if self._events is None or len(self._events) != depth:
                self._events = (wt.HANDLE * depth)(*(s.event for s in self._slots))
            intervals = (ctypes.c_uint64 * (3*len(spans)))(*(n for span in spans for n in span))
            err = self._native(self.handle,address,view.nbytes,intervals,len(spans),chunk,self._events,depth)
            if err:
                raise ctypes.WinError(err)
            self.native_calls += 1
            return

        pending = deque()
        actual = wt.DWORD()

        def complete():
            slot, count = pending[0]
            if not _wait(self.handle, ctypes.byref(slot), ctypes.byref(actual), True):
                raise ctypes.WinError(ctypes.get_last_error())
            pending.popleft()
            if actual.value != count:
                raise OSError(errno.EIO, f"Short overlapped read ({actual.value}/{count})")
            return slot

        try:
            for dst, size, offset in spans:
                for start in range(0, size, chunk):
                    slot = self._slots[len(pending)] if len(pending) < len(self._slots) else complete()
                    count = min(size - start, chunk)
                    pos = offset + start
                    slot.internal = slot.internal_high = 0
                    slot.offset, slot.offset_high = pos & 0xffffffff, pos >> 32
                    pending.append((slot, count))
                    if not _read(self.handle, address + dst + start, count, None, ctypes.byref(slot)):
                        error = ctypes.get_last_error()
                        if error != _IO_PENDING:
                            pending.pop()
                            raise ctypes.WinError(error)
            while pending:
                complete()
        finally:
            # CancelIoEx only requests cancellation. A completed, cancelled or
            # failed request must be observed before reusing any of its memory.
            if pending:
                _cancel(self.handle, None)
                for slot, _ in pending:
                    _wait(self.handle, ctypes.byref(slot), ctypes.byref(actual), True)


if sys.platform.startswith("linux"):
    # WindowsShard, its callers and their fallbacks are shared by both systems.
    from .t8_posix_io import DirectFile as OverlappedFile  # noqa: F811
