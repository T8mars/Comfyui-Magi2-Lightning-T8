# SPDX-License-Identifier: Apache-2.0
"""Offline DMD2 revision and loading checks. No published weights required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from backend import t8_dmd as dmd, t8_lora
from tools import download_lora as download


class DMDRevisions(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / dmd.G0042

    def test_pinned_versions(self):
        self.assertEqual(download.ENTRY, download.VERSIONS["v3"])
        for key, file, size, prefix in [("v3", dmd.G0042, 113280072, "585b6825"),
                                        ("v4", dmd.G0120, 240699960, "e198caa3")]:
            val = download.destination(self.root, key)
            self.assertEqual((val["path"], val["source"]), (file, "loras/" + file))
            self.assertEqual(val["size"], size)
            self.assertRegex(val["sha256"], "^" + prefix + "[0-9a-f]{56}$")
            self.assertRegex(val["revision"], "^[0-9a-f]{40}$")

    def test_hash_and_length_both_required(self):
        self.path.write_bytes(b"older")
        known = dmd.digest(self.path)
        with patch.object(dmd, "ORIGINAL_SIZE", 5), patch.object(dmd, "ORIGINAL_HASH", known):
            self.assertTrue(dmd.is_original(self.path))
            self.assertEqual(download.destination(self.root, "v3")["path"], dmd.CLEAN_NAME)
            self.assertEqual(self.path.read_bytes(), b"older")
            self.path.write_bytes(b"other")
            self.assertFalse(dmd.is_original(self.path))
            self.assertEqual(download.destination(self.root, "v3")["path"], dmd.G0042)
            self.path.write_bytes(b"larger")
            with patch.object(dmd, "digest", side_effect=AssertionError):
                self.assertFalse(dmd.is_original(self.path))

    def test_offline_verification_does_not_overwrite_unknown_file(self):
        self.path.write_bytes(b"local")
        entry = dict(path=dmd.G0042, size=5, sha256=dmd.digest(self.path))
        download.verify(self.root, entry)
        self.path.write_bytes(b"other")
        with self.assertRaises(OSError):
            download.verify(self.root, entry)
        self.assertEqual(self.path.read_bytes(), b"other")

    def test_only_exact_legacy_adapter_excludes_edge_layers(self):
        data, names, shapes = {}, {}, {}
        for layer in range(40):
            for proj in range(4):
                stem = f"block.layers.{layer}.p{proj}"
                names[stem] = (stem + ".weight", None)
                shapes[stem + ".weight"] = (1, 1, 1)
                for kind in ("A", "B"):
                    data[stem + ".lora_" + kind] = torch.ones(1, 1)
        save_file(data, self.path)
        with patch.object(t8_lora, "_names", return_value=names), \
             patch.object(t8_lora, "shapes", return_value=shapes):
            regular, report = t8_lora.read(self.path)
            self.assertEqual(len(regular), 160)
            self.assertNotIn("excluded_layers", report)
            with patch.object(dmd, "is_original", return_value=True):
                clean, report = t8_lora.read(self.path)
                self.assertEqual((report["targets"], report["excluded_tensors"]), (144, 32))
                self.assertEqual(report["excluded_layers"], [0, 1, 38, 39])
                self.assertEqual(set(clean), {k for k in regular if 2 <= int(k.split(".")[2]) <= 37})
                data.pop("block.layers.0.p0.lora_A")
                save_file(data, self.path)
                with self.assertRaisesRegex(ValueError, "changed"):
                    t8_lora.read(self.path)
