"""Only positional, non-mapping safetensors handles can span layers."""
import errno
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from backend import t8_win_maps as wm
from backend.weights import PinnedStaging


class TestReaders(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.files = [Path(root.name) / (k + ".safetensors") for k in ("core", "a", "b", "c")]
        for i, p in enumerate(self.files):
            save_file({"row": torch.arange(20) + i}, p, metadata={"role": "original"})
        self.staging = PinnedStaging()
        self.addCleanup(self.staging.clear)
        for c in (patch.object(wm, "enabled", return_value=True),
                  patch.dict(os.environ, {"MAGI2_T8_SHARD_HANDLES": "1"})):
            c.start()
            self.addCleanup(c.stop)

    def prepare(self, interrupt=lambda: None):
        wm.prepare(self.staging, self.files[:3], self.files[3:], [0, 1], interrupt)
        return self.staging.shards

    def test_shared_only_scoped_handles_and_interruptible(self):
        calls = Mock()
        with patch.object(wm, "safe_open", wraps=wm.safe_open) as opens:
            group = self.prepare(calls)
            if not group:
                self.skipTest("pread unavailable")
            self.assertIs(group, self.prepare(calls))
            self.assertEqual(calls.call_count, 3)
            for i in (3, 2, 1, 2):
                with wm.acquire(self.staging, self.files[i]) as f:
                    self.assertEqual(f.get_tensor("row")[0].item(), i)
                    self.assertTrue(f.streaming)
            self.assertEqual(opens.call_count, 3)
            self.assertEqual(group.hits, 4)
            with wm.acquire(self.staging, self.files[0]) as f:
                self.assertNotIn(self.files[0], group.handles)
                self.assertEqual(f.get_tensor("row")[0].item(), 0)
            self.assertEqual(opens.call_count, 4)
            handles = [h._file for _, h in group.handles.values()]
            self.staging.clear()
        self.assertTrue(all(h.closed for h in handles))
        self.assertFalse(group.handles)
        with self.assertRaises(RuntimeError), group.open(self.files[1]):
            pass

    def test_header_rechecked_even_with_same_file_identity(self):
        group = self.prepare()
        if not group:
            self.skipTest("pread unavailable")
        p = self.files[1]
        saved = wm._stamp
        def different(path):
            ident, _ = saved(path)
            return ident, bytes(32)
        with patch.object(wm, "_stamp", side_effect=different):
            with self.assertRaisesRegex(OSError, "changed"), wm.acquire(self.staging, p):
                pass

    def test_preparation_error_closes_opened_shards(self):
        from contextlib import contextmanager
        handles = []
        real = wm.layer
        @contextmanager
        def watch(path):
            with real(path) as f:
                if not isinstance(f, wm._Slices):
                    self.skipTest("pread unavailable")
                handles.append(f._file)
                yield f
        with patch.object(wm, "layer", watch):
            with self.assertRaises(KeyboardInterrupt):
                self.prepare(Mock(side_effect=[None, None, KeyboardInterrupt()]))
        self.assertEqual(len(handles), 2)
        self.assertTrue(all(f.closed for f in handles))
        self.assertFalse(self.staging.shards)

    def test_backend_and_handle_fallbacks(self):
        def legacy(path, framework, device):
            return safe_open(path, framework=framework, device=device)
        with patch.object(wm, "safe_open", legacy):
            # Only Windows charges a mapped file to the process.
            group = self.prepare()
            self.assertEqual(bool(group), sys.platform != "win32")
            with wm.acquire(self.staging, self.files[1]) as handle:
                self.assertEqual(handle.get_tensor("row")[0].item(), 1)
            if group:
                group.close()
        self.staging.shards = None
        with patch.object(wm, "layer", side_effect=OSError(errno.EMFILE, "limit")):
            self.assertFalse(self.prepare())
        self.staging.shards = None
        with patch.object(wm, "layer", side_effect=OSError(errno.EIO, "unexpected")):
            with self.assertRaises(OSError):
                self.prepare()
        self.staging.shards = None
        with patch.object(wm, "_private_bytes", side_effect=[1, 2**30]):
            self.assertFalse(self.prepare())

    def test_legacy_signature_opens_once_without_a_backend_probe(self):
        def legacy(path, framework, device):
            return safe_open(path, framework=framework, device=device)

        self.assertFalse(wm._accepts_backend(legacy))
        self.assertTrue(wm._accepts_backend(lambda path, **kwargs: None))
        self.assertTrue(wm._accepts_backend(lambda path, *, backend=None: None))
        with (patch.object(wm, "_HAS_BACKEND", wm._accepts_backend(legacy)),
              patch.object(wm, "safe_open", wraps=legacy) as opens):
            raw, positional = wm._open(self.files[1], True)
            self.assertFalse(positional)
            with raw as handle:
                self.assertEqual(handle.get_tensor("row")[0].item(), 1)
            opens.assert_called_once_with(self.files[1], framework="pt", device="cpu")

    def test_explicit_opt_out_and_duplicate_paths(self):
        with patch.dict(os.environ, {"MAGI2_T8_SHARD_HANDLES": "0"}):
            self.assertFalse(self.prepare())
        other = SimpleNamespace()
        with patch.object(wm, "safe_open", wraps=wm.safe_open) as opens:
            wm.prepare(other, [None, self.files[1]], [self.files[1]], [0], lambda: None)
            if other.shards:
                self.addCleanup(other.shards.close)
                self.assertEqual(opens.call_count, 1)
