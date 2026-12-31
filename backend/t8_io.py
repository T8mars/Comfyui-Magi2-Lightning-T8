"""Direct shard staging into existing pinned buffers, with independent read cursors."""
from __future__ import annotations

import errno
import logging
import os
import sys
import threading

from . import t8_posix_io


def windows_readinto():
    """Allow an A/B run with the original mmap-to-pinned copy path."""
    return sys.platform == "win32" and os.environ.get(
        "MAGI2_T8_WIN_READINTO", "1"
    ).strip().lower() not in ("0", "off", "false", "no")


def windows_overlapped(profile="system"):
    """Opt in to concurrent direct requests on a single shard handle.

    Linux serves the same windows_nvme profile with O_DIRECT. Its other
    profiles keep the original pread and page-cache readahead path.
    """
    if profile == "windows_nvme" and t8_posix_io.enabled():
        return True
    return windows_readinto() and (profile == "windows_nvme" or
        (profile == "system" and os.getenv("MAGI2_T8_WIN_OVERLAPPED", "0") == "1"))


def windows_uncached():
    return sys.platform == "win32" and (
        os.getenv("MAGI2_T8_WIN_UNBUFFERED", "0") == "1" or windows_overlapped())


def _request_size(largest):
    # Allow one page of alignment padding on a 32-expert gate/up batch.
    default = 8 if largest <= 32 * 1024**2 + 4096 else 32
    setting = os.getenv("MAGI2_T8_WIN_IO_MIB", "")
    return (int(setting) if setting in ("8", "16", "32") else default) * 1024**2


def sector_window(start, size, file_offset, file_size):
    """Return aligned file and buffer windows for a single exclusive slab region.

    The caller owns the padding up to the next page on either side. Do not
    read past EOF on the final page, use the existing mapped tensor instead.
    """
    lead = file_offset & 4095
    span = (lead + size + 4095) & ~4095
    base = (start + 4095) & ~4095
    if file_offset - lead + span > file_size:
        return None
    return base + lead, base, file_offset - lead, span


def windows_readahead_workers():
    """Additional shard warming is opt-in because Windows lacks POSIX eviction hints."""
    if sys.platform != "win32":
        return 0
    try:
        return min(4, max(0, int(os.environ.get("MAGI2_T8_WIN_READAHEAD", "0"))))
    except ValueError:
        return 0


def _identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _read_exact(file, dst, offset):
    """Fill a writable byte view. Partial reads must never transfer stale slab bytes."""
    if file.seek(offset) != offset:
        raise OSError(errno.EIO, "Failed to seek to MAGI-2 expert weights")
    while dst:
        try:
            count = file.readinto(dst[:8 * 1024**2])
        except InterruptedError:
            continue
        if not count:
            raise OSError(errno.EIO, "Short read of MAGI-2 expert weights")
        dst = dst[count:]


class WindowsShard:
    """One handle per staging thread, scoped to a single BankReader.

    Windows has no os.pread. Reopening the file independently per worker avoids
    sharing a seek cursor. BankReader drains its staging job before close().
    """
    def __init__(self, path, stat, profile="system"):
        self.path = path
        self._identity = _identity(stat)
        self._local = threading.local()
        self._handles = []
        self._lock = threading.Lock()
        self.failed = False
        self.size = stat.st_size
        self.overlapped = windows_overlapped(profile)
        self.uncached = self.overlapped or (profile == "system" and windows_uncached())
        self._async_file = None
        self._stripe = None

    def _close_async(self):
        if self._async_file is not None:
            reader, self._async_file = self._async_file, None
            try:
                reader.close()
            except OSError:
                pass

    def read_many(self, view, spans):
        """Fill a complete batch on the staging thread before its H2D copy.

        Retry the whole batch through a new buffered handle on I/O failure.
        A second failure propagates to the caller's mapped-tensor fallback.
        """
        if self.failed or not self.overlapped:
            raise OSError(errno.EIO, "Overlapped reads disabled for this bank")
        if not spans:
            return
        if any(off < 0 or nb <= 0 or pos < 0 or pos + nb > view.nbytes or off + nb > self.size
               for pos, nb, off in spans):
            raise OSError(errno.EINVAL, "Direct read exceeds slab or shard")
        try:
            if self._async_file is None:
                from .t8_overlapped import OverlappedFile
                self._async_file = OverlappedFile(self.path)
            reader = self._async_file
            if _identity(os.fstat(reader.fd)) != self._identity:
                raise OSError(errno.EIO, "Shard changed since mapping")
            reader.read_many(view, spans, _request_size(max(nb for _, nb, _ in spans)))
            if _identity(os.fstat(reader.fd)) != self._identity:
                raise OSError(errno.EIO, "Shard changed during overlapped read")
            return
        except (ImportError, OSError, AttributeError, MemoryError, BufferError, ValueError) as error:
            self._close_async()
            self.overlapped = self.uncached = False
            logging.getLogger(__name__).warning(
                "Overlapped read unavailable for %s, retrying with buffered reads: %s",
                self.path, error,
            )
        for pos, nb, off in spans:
            self.readinto(view[pos:pos + nb], off)

    def _handle(self):
        file = getattr(self._local, "file", None)
        if file is None:
            if self.uncached:
                from .t8_direct import open_uncached
                file = open_uncached(self.path)
            else:
                file = open(self.path, "rb", buffering=0)
            try:
                if _identity(os.fstat(file.fileno())) != self._identity:
                    raise OSError(errno.EIO, "Shard changed since mapping")
            except BaseException:
                file.close()
                raise
            with self._lock:
                self._handles.append(file)
            self._local.file = file
        return file

    def readinto(self, dst, offset):
        if self.failed:
            raise OSError(errno.EIO, "Direct shard reads disabled for this bank")
        try:
            _read_exact(self._handle(), dst, offset)
        except OSError as error:
            # The caller waits for all slices and restores the full tensor from
            # the original safetensors mapping if any slice failed.
            with self._lock:
                if not self.failed:
                    self.failed = True
                    logging.getLogger(__name__).warning(
                        "MAGI-2 direct read failed for %s, reverting to mapped weights: %s",
                        self.path, error,
                    )
            raise

    def close(self):
        if getattr(self,"_stripe",None) is not None:
            stripe, self._stripe = self._stripe, None
            stripe.close()
        self._close_async()
        for file in self._handles:
            try:
                file.close()
            except OSError:
                pass
        self._handles.clear()
        self._local = threading.local()
