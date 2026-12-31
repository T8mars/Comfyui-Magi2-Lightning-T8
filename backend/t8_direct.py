"""Open a shard for synchronous, sector-aligned reads only."""
from __future__ import annotations

import errno
import io
import os
import sys


if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _GENERIC_READ = 0x80000000
    _FILE_SHARE_READ_WRITE_DELETE = 0x00000007
    _OPEN_EXISTING = 3
    _FILE_FLAG_NO_BUFFERING = 0x20000000
    _INVALID_HANDLE = wintypes.HANDLE(-1).value
    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _create_file = _kernel.CreateFileW
    _create_file.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    _create_file.restype = wintypes.HANDLE
    _close_handle = _kernel.CloseHandle
    _close_handle.argtypes = (wintypes.HANDLE,)
    _close_handle.restype = wintypes.BOOL

    def _open_fd(path, flags):
        handle = _create_file(
            path, _GENERIC_READ, _FILE_SHARE_READ_WRITE_DELETE, None,
            _OPEN_EXISTING, _FILE_FLAG_NO_BUFFERING, None,
        )
        if handle == _INVALID_HANDLE:
            error = ctypes.WinError(ctypes.get_last_error())
            error.filename = path
            raise error
        try:
            # Once adopted, FileIO owns the fd and its underlying OS handle.
            return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
        except BaseException:
            _close_handle(handle)
            raise


def open_uncached(path) -> io.FileIO:
    """Return an independent read cursor for one staging thread.

    Seek position, readinto buffer address and byte count must all be sector
    aligned. A read straddling EOF may return fewer bytes than requested.
    Errors propagate to the shard reader so it can fall back to mapped data.
    """
    if sys.platform.startswith("linux"):
        from .t8_posix_io import open_uncached as open_direct
        return open_direct(path)
    if os.name != "nt":
        raise OSError(errno.ENOTSUP, "Uncached shard reads require Windows or Linux")
    return io.FileIO(os.fsdecode(path), "rb", opener=_open_fd)
