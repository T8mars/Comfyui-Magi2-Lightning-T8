# SPDX-License-Identifier: Apache-2.0
"""Linux O_DIRECT reads, their fallbacks, and the staging path that uses them."""
import ctypes
import errno
import os
import sys
import tempfile
import threading
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from backend import t8_cache_io, t8_io, t8_overlapped, t8_posix_io as posix, weights

PAGE = 4096
MIB = 1024**2


def aligned(n):
    buf = bytearray(n + PAGE)
    shift = -ctypes.addressof(ctypes.c_char.from_buffer(buf)) % PAGE
    return memoryview(buf)[shift:shift + n]


class Selection(unittest.TestCase):
    def test_only_the_direct_profile_changes_on_linux(self):
        with (patch.object(sys, "platform", "linux"), patch.dict(os.environ, MAGI2_T8_WIN_OVERLAPPED="1"),
              patch.object(os, "O_DIRECT", 0o40000, create=True),
              patch.object(os, "preadv", Mock(), create=True),
              patch.object(os, "posix_fadvise", Mock(), create=True)):
            os.environ.pop("MAGI2_T8_POSIX_DIRECT", None)
            self.assertTrue(t8_io.windows_overlapped("windows_nvme"))
            self.assertTrue(t8_cache_io.supported("windows_nvme"))
            # Direct reads bypass the page cache, so warming it is wasted I/O.
            self.assertFalse(weights.supports_readahead("windows_nvme"))
            for profile in ("system", "buffered"):
                self.assertFalse(t8_io.windows_overlapped(profile))
                self.assertFalse(t8_cache_io.supported(profile))
                self.assertTrue(weights.supports_readahead(profile))
            self.assertFalse(t8_io.windows_readinto())
            self.assertFalse(t8_io.windows_uncached())
            os.environ["MAGI2_T8_POSIX_DIRECT"] = "0"
            self.assertFalse(t8_io.windows_overlapped("windows_nvme"))
            self.assertTrue(weights.supports_readahead("windows_nvme"))
        with patch.object(sys, "platform", "darwin"):
            self.assertFalse(t8_io.windows_overlapped("windows_nvme"))

    def test_queue_depth(self):
        for value, expected in (("1", 1), ("8", 8), ("0", 1), ("999", 64), ("bad", 16)):
            with patch.dict(os.environ, MAGI2_T8_POSIX_QUEUE=value):
                self.assertEqual(posix.queue_depth(), expected)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux only")
class DirectReads(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "分片.bin"
        self.data = os.urandom(9 * MIB + 3 * PAGE)
        self.path.write_bytes(self.data)
        os.environ.pop("MAGI2_T8_POSIX_DIRECT", None)

    def test_split_batches_keep_gaps_untouched(self):
        self.assertIs(t8_overlapped.OverlappedFile, posix.DirectFile)
        spans = [(0, 5 * MIB + PAGE, 2 * PAGE), (6 * MIB, PAGE, 9 * MIB + 2 * PAGE), (7 * MIB, 3 * MIB, 0)]
        for depth in ("1", "3", "16"):
            with self.subTest(depth=depth), patch.dict(os.environ, MAGI2_T8_POSIX_QUEUE=depth):
                view = aligned(11 * MIB)
                reader = posix.DirectFile(self.path)
                try:
                    reader.read_many(view, spans, 8 * MIB)
                finally:
                    reader.close()
                expected = bytearray(11 * MIB)
                for dst, size, offset in spans:
                    expected[dst:dst + size] = self.data[offset:offset + size]
                self.assertEqual(view, expected)

    def test_rejects_bad_spans_and_closed_files(self):
        view = aligned(4 * PAGE)
        reader = posix.DirectFile(self.path)
        for spans in ([(1, PAGE, 0)], [(0, PAGE + 1, 0)], [(0, PAGE, 512)], [(PAGE, 4 * PAGE, 0)],
                      [(0, 0, 0)], [(0, PAGE, -PAGE)], [(0, 2 * PAGE, 0), (PAGE, PAGE, 0)]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                reader.read_many(view, spans, MIB)
        with self.assertRaises(ValueError):
            reader.read_many(view[1:PAGE + 1], [(0, PAGE, 0)], MIB)
        with self.assertRaises(ValueError):
            reader.read_many(view.toreadonly(), [(0, PAGE, 0)], MIB)
        with self.assertRaises(ValueError):
            reader.read_many(view, [(0, PAGE, 0)], 64 * MIB)
        reader.close()
        reader.close()
        with self.assertRaises(OSError):
            reader.read_many(view, [(0, PAGE, 0)], MIB)

    def test_short_reads_resume_and_truncation_fails(self):
        real = os.preadv
        calls = []

        def partial(fd, buffers, offset):
            calls.append(offset)
            return real(fd, [buffers[0][:PAGE]], offset)

        view = aligned(4 * PAGE)
        reader = posix.DirectFile(self.path)
        self.addCleanup(reader.close)
        with patch.object(posix.os, "preadv", side_effect=partial):
            reader.read_many(view, [(0, 4 * PAGE, PAGE)], MIB)
        self.assertEqual(calls, [PAGE * i for i in range(1, 5)])
        self.assertEqual(view, self.data[PAGE:5 * PAGE])
        with self.assertRaisesRegex(OSError, "Short direct read"):
            reader.read_many(view, [(0, 2 * PAGE, len(self.data) - PAGE)], MIB)

    def test_every_request_retires_before_an_error(self):
        first, release, running = threading.Event(), threading.Event(), []

        def read(fd, buffers, offset):
            if not offset:
                first.wait(10)
                raise OSError(errno.EIO, "simulated")
            running.append(offset)
            first.set()
            release.wait(10)
            running.remove(offset)
            return len(buffers[0])

        reader = posix.DirectFile(self.path)
        self.addCleanup(reader.close)
        timer = threading.Timer(.2, release.set)
        timer.start()
        with patch.dict(os.environ, MAGI2_T8_POSIX_QUEUE="4"), patch.object(posix.os, "preadv", side_effect=read):
            with self.assertRaisesRegex(OSError, "simulated"):
                reader.read_many(aligned(8 * MIB), [(0, 8 * MIB, 0)], 8 * MIB)
        self.assertFalse(running)
        timer.join()

    def test_buffered_fallback_without_o_direct(self):
        real = os.open

        def refuse(path, flags, *args, **kwargs):
            if flags & os.O_DIRECT:
                raise OSError(errno.EINVAL, "No O_DIRECT")
            return real(path, flags, *args, **kwargs)

        view = aligned(8 * PAGE)
        posix._note_buffered.cache_clear()
        with patch.object(posix.os, "open", side_effect=refuse), self.assertLogs(posix.log, "WARNING") as logs:
            for _ in range(2):
                reader = posix.DirectFile(self.path)
                self.assertFalse(reader.direct)
                reader.read_many(view, [(0, 8 * PAGE, PAGE)], MIB)
                reader.close()
        self.assertEqual(view, self.data[PAGE:9 * PAGE])
        self.assertEqual(len(logs.output), 1)
        with patch.object(posix.os, "open", side_effect=PermissionError(errno.EACCES, "denied")):
            self.assertRaises(PermissionError, posix.DirectFile, self.path)

    def test_uncached_cursor(self):
        from backend.t8_direct import open_uncached
        view = aligned(3 * PAGE)
        with open_uncached(self.path) as file:
            t8_io._read_exact(file, view, 2 * PAGE)
        self.assertEqual(view, self.data[2 * PAGE:5 * PAGE])

    def test_cached_tensors_come_from_the_file(self):
        path = self.path.with_suffix(".safetensors")
        value = torch.randint(0, 255, (3 * MIB + 7,), dtype=torch.uint8)
        save_file({"a": torch.zeros(3), "b": value, "z": torch.zeros(2 * PAGE, dtype=torch.uint8)}, path)
        st = path.stat()
        span = weights._tensor_offsets(str(path), st.st_size, st.st_mtime_ns)["b"]
        with patch.object(posix, "_read_range", side_effect=posix._read_range) as reads:
            loaded = t8_cache_io.load_tensor(path, st, span, value)
        self.assertGreater(reads.call_count, 1)
        self.assertTrue(torch.equal(loaded, value))


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux only")
class Staging(unittest.TestCase):
    """BankReader on a CPU device. Only the pinned allocation and the CUDA stream are fakes."""

    @contextmanager
    def reader(self, path, profile):
        real_empty = torch.empty

        def unpinned(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return real_empty(*args, **kwargs)

        with ExitStack() as stack:
            handle = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            bank = weights.Matrix(handle, "bank", (8, 128, 128), source=path)
            staging = weights.PinnedStaging(profile)
            stack.callback(staging.clear)
            reader = weights.BankReader(bank, bank, "cpu", True, staging)
            reader.stream = Mock()
            reader._on_device = False
            stack.enter_context(patch("torch.empty", side_effect=unpinned))
            stack.enter_context(patch("torch.cuda.device"))
            stack.enter_context(patch("torch.cuda.stream"))
            stack.enter_context(reader)
            yield reader, staging

    def test_profiles_and_failed_reads_return_identical_rows(self):
        os.environ.pop("MAGI2_T8_POSIX_DIRECT", None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.safetensors"
            packed = torch.randint(-128, 128, (8, 128, 64), dtype=torch.int8)
            scale = torch.randn(8, 128)
            meta = torch.tensor(list(b'{"format":"convrot_w4a4","num_experts":8}'), dtype=torch.uint8)
            save_file({"bank.weight": packed, "bank.weight_scale": scale, "bank.comfy_quant": meta,
                       "tail": torch.zeros(4096)}, path)

            def broken(fd, direct, view, offset):
                view[:16] = b"X" * 16
                raise OSError(errno.EIO, "simulated partial write")

            for profile, failure in (("system", False), ("windows_nvme", False), ("windows_nvme", True)):
                with (self.subTest(profile=profile, failure=failure), ExitStack() as stack,
                      self.reader(path, profile) as (reader, staging)):
                    source, = reader._fds.values()
                    if failure:
                        stack.enter_context(patch.object(posix, "_read_range", side_effect=broken))
                    for first, last in ((0, 2), (3, 7), (4, 8)):
                        for weight, rows in reader._stage((first, last))[0]:
                            self.assertTrue(torch.equal(weight, packed[first:last]))
                            self.assertTrue(torch.equal(rows, scale[first:last]))
                    if profile == "system":
                        self.assertIsInstance(source, int)
                        self.assertEqual(staging.overlapped_batches, 0)
                    else:
                        self.assertIsInstance(source, t8_io.WindowsShard)
                        self.assertEqual(source.overlapped, not failure)
                        self.assertEqual(staging.overlapped_batches, 0 if failure else 3)

    def test_replaced_shard_uses_mapped_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.bin"
            path.write_bytes(bytes(4 * PAGE))
            shard = t8_io.WindowsShard(path, path.stat(), "windows_nvme")
            path.write_bytes(bytes(5 * PAGE))
            with self.assertLogs(t8_io.__name__, "WARNING"), self.assertRaises(OSError):
                shard.read_many(aligned(PAGE), [(0, PAGE, 0)])
            self.assertTrue(shard.failed)
            shard.close()


if __name__ == "__main__":
    unittest.main()
