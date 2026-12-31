# SPDX-License-Identifier: Apache-2.0
"""Parallel O_DIRECT shard reads for Linux, with the interface of t8_overlapped.

A batch is split into aligned requests which wait in preadv() on a small shared
thread pool. The GIL is released during I/O. Every request retires before
read_many() returns or raises, so the caller can retry into the same slab.
"""
from __future__ import annotations

import ctypes
import errno
import io
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

_PAGE = 4096
_MIN_REQUEST = 1024**2
_QUEUE = 16
_OFF = ("0", "off", "false", "no")
log = logging.getLogger(__name__)


def enabled():
    """MAGI2_T8_POSIX_DIRECT=0 restores the page-cache reader for an A/B run."""
    return (sys.platform.startswith("linux") and hasattr(os, "O_DIRECT") and hasattr(os, "preadv")
            and os.environ.get("MAGI2_T8_POSIX_DIRECT", "1").strip().lower() not in _OFF)


def queue_depth():
    """Outstanding requests per process. Network volumes gain up to about 16."""
    try:
        depth = int(os.environ.get("MAGI2_T8_POSIX_QUEUE", _QUEUE))
    except ValueError:
        return _QUEUE
    return min(64, max(1, depth))


@lru_cache(maxsize=1)
def _workers(pid, depth):
    # Keyed by process, threads do not survive a fork.
    return ThreadPoolExecutor(max_workers=depth, thread_name_prefix="magi-direct")


@lru_cache(maxsize=1)
def _note_buffered():
    log.warning("The MAGI-2 model volume does not support O_DIRECT. Using parallel buffered reads.")


def _open_fd(path):
    """Return a file descriptor and whether it bypasses the page cache."""
    flags = os.O_RDONLY | os.O_CLOEXEC
    try:
        return os.open(path, flags | os.O_DIRECT), True
    except OSError as error:
        # tmpfs on older kernels and some FUSE mounts reject the flag.
        if error.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
    fd = os.open(path, flags)
    _note_buffered()
    return fd, False


def open_uncached(path) -> io.FileIO:
    """Return an independent cursor for sector-aligned synchronous reads."""
    return io.FileIO(os.fspath(path), "rb", opener=lambda name, _: _open_fd(name)[0])


def _read_range(fd, direct, view, offset):
    done, size = 0, view.nbytes
    while done < size:
        count = os.preadv(fd, (view[done:],), offset + done)
        # An unaligned remainder can only be the end of a truncated file.
        if count <= 0 or (direct and count % _PAGE):
            raise OSError(errno.EIO, f"Short direct read ({done + max(0, count)}/{size})")
        done += count


class DirectFile:
    """One descriptor per BankReader. Explicit offsets, no cursor and no data buffers."""

    def __init__(self, path):
        self.fd = None
        self.fd, self.direct = _open_fd(os.fspath(path))

    def close(self):
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)

    def read_many(self, view, spans, chunk):
        """Read (destination byte offset, byte count, file offset) spans in order."""
        if self.fd is None:
            raise OSError(errno.EBADF, "Closed direct shard")
        if not (_PAGE <= chunk <= 32 * 1024**2 and not chunk % _PAGE):
            raise ValueError("Invalid direct request size")
        if view.readonly or not view.c_contiguous or view.itemsize != 1 or not view.nbytes:
            raise ValueError("Expected writable contiguous bytes")
        view = view.cast("B")
        address = ctypes.addressof(ctypes.c_ubyte.from_buffer(view))
        end = total = 0
        for dst, size, offset in spans:
            if (dst < end or size <= 0 or offset < 0 or dst + size > view.nbytes
                    or (address | dst | size | offset) % _PAGE or offset + size >= 2**63):
                raise ValueError("Overlapping, out-of-range or unaligned direct reads")
            end = dst + size
            total += size
        if not total:
            return
        # Keep the whole queue busy on small batches. Never exceed the request
        # size which the caller selected for its larger ones.
        depth = queue_depth()
        share = -(-total // depth)
        chunk = min(chunk, max(_MIN_REQUEST, -(-share // _MIN_REQUEST) * _MIN_REQUEST))
        requests = [(view[dst + a:dst + min(a + chunk, size)], offset + a)
                    for dst, size, offset in spans for a in range(0, size, chunk)]
        if len(requests) == 1 or depth == 1:
            for part, offset in requests:
                _read_range(self.fd, self.direct, part, offset)
            return
        pool = _workers(os.getpid(), depth)
        jobs = []
        try:
            for part, offset in requests:
                jobs.append(pool.submit(_read_range, self.fd, self.direct, part, offset))
            for job in jobs:
                job.result()
        finally:
            # No worker may still write into the slab when a failed batch is
            # retried, or hold this descriptor when the shard is closed.
            for job in jobs:
                if not job.cancel():
                    job.exception()
