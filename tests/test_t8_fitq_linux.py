# SPDX-License-Identifier: Apache-2.0
"""Exercise Linux row admission, actual POSIX pread and the CPU side of staging."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

import nodes
from backend import t8_cgroup as groups
from backend import t8_fitq as ft
from backend import t8_fitq_linux as linux
from backend import t8_fitq_residency as resident
from backend import t8_perf, weights

G = 1024**3


class LinuxMemory(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def files(self, name, **kw):
        p = self.root / name
        p.mkdir(parents=True, exist_ok=True)
        for k, v in kw.items():
            (p / ("memory." + k)).write_text(str(v), encoding="ascii")
        return p

    def test_delegated_v2_counts_siblings_and_respects_throttling(self):
        self.files(".", max="max")
        self.files("tenant", max=64*G, current=48*G, stat=f"inactive_file {G}\n")
        child = self.files("tenant/job", max=48*G, high=24*G, current=9*G)
        def avail():
            return groups.available(self.root, membership="0::/tenant/job")
        self.assertEqual(avail(), 15*G)
        (child / "memory.high").write_text("max")
        self.assertEqual(avail(), 17*G)
        (child / "memory.current").write_text(str(47*G))
        self.assertEqual(avail(), G)

    def test_v1_hierarchy_and_stat_fallback(self):
        self.files("memory", limit_in_bytes=2**63-4096)
        self.files("memory/a", limit_in_bytes=20*G, usage_in_bytes=18*G,
                   stat=f"total_inactive_file {G}\ntotal_active_file {G}\n")
        self.files("memory/a/b", limit_in_bytes=16*G, usage_in_bytes=8*G)
        args = {"membership": "2:cpu:/other\n7:cpuacct,memory:/a/b"}
        self.assertEqual(groups.available(self.root, **args), 4*G)

    def test_v2_only_clean_file_cache_counts_towards_the_budget(self):
        self.files(".", max=24*G, current=22*G,
                   stat=f"inactive_file {4*G}\nactive_file {8*G}\nfile_dirty {3*G}\nfile_writeback {G}\n")
        self.assertEqual(groups.available(self.root), 10*G)
        self.files(".", stat=f"inactive_file {G}\nfile_writeback {2*G}\n")
        self.assertEqual(groups.available(self.root), 2*G)

    def test_v1_uses_hierarchical_dirty_and_writeback_counters(self):
        self.files("memory", limit_in_bytes=32*G, usage_in_bytes=28*G,
                   stat=f"total_inactive_file {4*G}\ntotal_active_file {6*G}\n"
                        f"dirty {G}\ntotal_dirty {2*G}\ntotal_writeback {G}\n")
        self.assertEqual(groups.available(self.root), 11*G)

    def test_custom_mount_and_namespace(self):
        base = self.files("pod root", max=24*G, current=18*G)
        self.files("pod root/x", max=12*G, current=11*G)
        mount = str(base).replace(" ", r"\040")
        line = f"39 1 0:25 /host/pod {mount} rw - cgroup2 cgroup rw"
        for loc, result in [("/host/pod/x", G), ("/x", G), ("/", 6*G), ("/../../x", 6*G)]:
            self.assertEqual(groups.available(self.root, membership="0::"+loc, mounts=line), result)

    def test_missing_stat_not_unbounded_and_invalid_usage_stops_growth(self):
        self.files(".", max=20*G, current=18*G, stat="broken\ninactive_file junk\n")
        self.assertEqual(groups.available(self.root), 2*G)
        self.files(".", current="unknown")
        self.assertEqual(groups.available(self.root), 0)
        self.files(".", current=35*G)
        self.assertEqual(groups.available(self.root), 0)


class CacheProbe(TestCase):
    def test_read_only_probe(self):
        from safetensors.torch import save_file
        from tools.check_fitq_linux import probe, COUNT
        with TemporaryDirectory() as directory:
            path = Path(directory) / "moe_layer_02.safetensors"
            tensors = {f"block.layers.2.mlp.heads.0.{name}.streams":
                       torch.arange(256 * n, dtype=torch.int32).view(256, n)
                       for name, n in (("w13", 8), ("w2", 4))}
            save_file(tensors, path)
            original = path.read_bytes()
            if not linux.sys.platform.startswith("linux") or weights._LIBC_PREAD is None:
                with self.assertRaisesRegex(RuntimeError, "Linux"):
                    probe(directory)
                return
            with patch.dict(os.environ, MAGI2_T8_POSIX_DIRECT="0"):
                self.assertEqual(probe(directory)["auto_nvme"], "linux_pread")
            with patch.dict(os.environ, MAGI2_T8_POSIX_DIRECT="1"):
                report = probe(directory)
                if hasattr(os, "O_DIRECT") and hasattr(os, "preadv"):
                    self.assertIn(report["auto_nvme"], ("linux_direct", "linux_buffered"))
                    with patch("backend.t8_posix_io._open_fd", side_effect=lambda path: (os.open(path, os.O_RDONLY), False)):
                        self.assertEqual(probe(directory)["auto_nvme"], "linux_buffered")
                    def bad_read(view, spans):
                        view[:] = bytes(view.nbytes)

                    with patch("backend.t8_io.WindowsShard.read_many", side_effect=bad_read):
                        with self.assertRaisesRegex(RuntimeError, "auto_nvme bytes"):
                            probe(directory)
            self.assertEqual(report["pread_bytes"], [COUNT * 48, 0])
            self.assertEqual(report["hit_bytes"], COUNT * 48)
            self.assertTrue(report["identical"])
            self.assertEqual(path.read_bytes(), original)
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "layer-02"):
                probe(path)


class LinuxFITQ(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"MAGI2_T8_HOT_ROWS": "1", "MAGI2_T8_GATHER": "1",
                                      "MAGI2_T8_PACK_DIR": ""})
        env.start()
        self.addCleanup(env.stop)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "layer.safetensors"
        self.raw = bytes(range(251))*64
        self.path.write_bytes(self.raw)
        self.fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        self.addCleanup(os.close, self.fd)
        self.identity = linux._identity(self.fd)
        self.stage = weights.PinnedStaging("linux_pread", ram_policy="fitq_stream")
        self.addCleanup(self.stage.clear)
        self.stage._slabs = [torch.empty(2048, dtype=torch.uint8) for _ in range(2)]
        self.rows = ft.HeadRows([0, 1, 3, 4], ((19,)*16, (2000,)*16), self.identity,
                                strides=(32, 16))
        self.options = weights.Swap(ram_policy="fitq_stream", fitq_residency="auto",
                                    io_profile="linux_pread", ram_cache_gb=24)
        self.owner = weights.HostCache(24, device="cuda")

    def test_reservation_is_independent_of_windows_loader(self):
        for profile in ("linux_pread", "windows_nvme"):
            with self.subTest(profile=profile), patch.object(linux.sys, "platform", "linux"), \
                    patch.object(weights, "_LIBC_PREAD", object()), \
                    patch.object(weights, "_available_ram", return_value=40*G):
                opts = weights.Swap(io_profile=profile, ram_policy="fitq_stream", fitq_residency="auto")
                owner = weights.HostCache(24, device="cuda")
                linux.configure(owner, opts)
                self.assertTrue(resident.supported(owner, opts))
                self.assertFalse(owner.direct_cache)
                self.assertTrue(owner.fitq_pread)
                handle = NS(keys=lambda: [])
                with patch.object(ft, "_tensor_offsets", return_value={}), \
                        patch("backend.t8_core_read.reserve", side_effect=AssertionError), \
                        patch("backend.t8_bulk.BulkCache", side_effect=AssertionError):
                    ft.cache_core(handle, self.path, owner, lambda: None, opts)
                self.assertEqual(owner.fitq_row_holdback, 20*G)
                self.assertEqual(owner.fitq_resident_policy, "heads")
                self.assertGreater(owner.fitq_row_bytes, 0)
                self.assertTrue(owner.fitq_core_sealed)

    def test_cross_platform_profile_and_legacy_compatibility(self):
        block = nodes.NODE_CLASS_MAPPINGS["T8MAGI2BlockSwap"]()
        policy = nodes.NODE_CLASS_MAPPINGS["T8MAGI2ExpertPolicy"]()
        import importlib.util
        import sys
        name = "_t8_linux_plugin"
        spec = importlib.util.spec_from_file_location(name, Path(nodes.__file__).with_name("__init__.py"))
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[name] = pkg
        self.addCleanup(sys.modules.pop, name, None)
        spec.loader.exec_module(pkg)
        from importlib import import_module
        reader = import_module(name + ".backend.t8_posix_io")
        for platform, direct, expected in (("linux", True, "windows_nvme"), ("linux", False, "linux_pread"),
                                           ("win32", False, "windows_nvme")):
            with patch.object(pkg.nodes, "sys", NS(platform=platform)), \
                    patch.object(reader, "enabled", return_value=direct):
                swap, = pkg.NODE_CLASS_MAPPINGS["T8MAGI2BlockSwap"]().settings(
                    0, 0, True, True, io_profile="auto_nvme")
                self.assertEqual(swap.io_profile, expected)
                result, = policy.settings(swap, ram_policy="fitq_auto")
                self.assertEqual(result.fitq_residency, "auto")
        self.assertIn("auto_nvme", block.INPUT_TYPES()["optional"]["io_profile"][0])
        for direct, expected in ((True, "windows_nvme"), (False, "linux_pread")):
            with patch.object(nodes.sys, "platform", "linux"), \
                    patch("backend.t8_posix_io.enabled", return_value=direct):
                self.assertEqual(policy.settings(weights.Swap(), ram_policy="fitq_auto")[0].io_profile, expected)

    def test_direct_reader_uses_the_shared_staging_path(self):
        opts = weights.Swap(io_profile="windows_nvme", ram_policy="fitq_stream", fitq_residency="auto")
        self.owner.direct_cache = True
        with patch.object(linux.sys, "platform", "linux"):
            linux.configure(self.owner, opts)
        self.assertFalse(self.owner.fitq_pread)
        self.assertEqual(self.owner.fitq_cache_backend, "linux_direct")
        self.assertTrue(resident.supported(self.owner, opts))
        report = dict(resident.report(self.owner), weight_format="magi2-fitq2-v1", fitq_residency_requested="auto")
        self.assertIn("并行直读", t8_perf.describe(report))

    def test_unavailable_pread_and_capped_ram_report_why(self):
        with patch.object(linux.sys, "platform", "linux"), patch.object(weights, "_LIBC_PREAD", None):
            linux.configure(self.owner, self.options)
        self.assertFalse(resident.supported(self.owner, self.options))
        self.assertIn("pread", resident.report(self.owner)["fitq_cache_reason"])
        c = weights.HostCache(4, device="cuda")
        with patch.object(linux.sys, "platform", "linux"), patch.object(weights, "_LIBC_PREAD", object()), \
                patch.object(weights, "_available_ram", return_value=44*G):
            linux.configure(c, self.options)
            with resident.core_budget(c, self.options):
                self.assertEqual(c.remaining, 4*G)
        report = resident.report(c)
        self.assertEqual(report["fitq_residency_active"], "off")
        self.assertIn("7 GiB", report["fitq_cache_reason"])
        summary = t8_perf.describe(dict(report, weight_format="magi2-fitq2-v1", fitq_residency_requested="auto"))
        self.assertIn("Linux pread", summary)
        self.assertIn("7 GiB", summary)

    def run_stage(self, *, active=None, fail=False):
        read_file = weights._read_staged_file
        native = weights._LIBC_PREAD is not None
        def read(fd, slab, pos, n, off):
            if fail:
                slab[pos:pos+n].fill_(234)
                raise OSError("injected short read")
            if native:
                return read_file(fd, slab, pos, n, off)
            memoryview(slab.numpy())[pos:pos+n] = self.raw[off:off+n]
        key = str(self.path)
        tensors = [[torch.frombuffer(bytearray(self.raw[off:off+6*w]), dtype=torch.uint8).reshape(6, 2, w//2)]
                   for off,w in ((19,32),(2000,16))]
        specs = ([(key,19,192)], [(key,2000,96)])
        with patch.object(weights, "_LIBC_PREAD", weights._LIBC_PREAD or object()), \
                patch.object(weights, "_read_staged_file", side_effect=read), \
                patch("torch.cuda.device"), patch("torch.cuda.stream"):
            out, _ = self.stage.stage_to(tensors, torch.device("cpu"), Mock(), file_specs=specs,
                                         fds={key:self.fd}, rows=(self.rows,0), active=active)
        for pair, expected in zip(out, tensors):
            ref = expected[0]
            if active:
                mask = torch.zeros(6, dtype=torch.bool)
                for a,b in active[1]:
                    mask[a:b] = True
                ref[~mask] = 0
            self.assertTrue(torch.equal(pair[0], ref))

    def test_both_planes_exact_and_second_pass_only_reads_misses(self):
        self.run_stage()
        self.assertEqual(self.stage.direct_bytes, 6*48)
        self.assertEqual(self.stage.row_fill_bytes, 4*48)
        self.run_stage()
        self.assertEqual(self.stage.direct_bytes, (6+2)*48)
        self.assertEqual(self.stage.row_hit_bytes, 4*48)
        self.assertEqual(self.stage.row_fill_bytes, 4*48)

    def test_all_hits_partial_routes_and_late_experts(self):
        mask = (6, ((0, 2), (3, 5)))
        self.run_stage(active=mask)
        self.run_stage(active=mask)
        self.assertEqual(self.stage.direct_bytes, 4*48)
        self.assertEqual(self.stage.skipped_bytes, 4*48)
        self.run_stage(active=(6, ((1, 5),)))
        self.assertEqual(self.stage.direct_bytes, 5*48)
        self.assertEqual(self.stage.row_hit_bytes, 7*48)

    def test_failed_reads_restore_exact_mmap_and_no_publication(self):
        self.run_stage(fail=True)
        self.assertEqual(self.stage.pread_retries, 2)
        self.assertFalse(any(self.rows.saved.values()))
        self.run_stage()
        self.assertEqual(self.stage.row_hit_bytes, 0)
        self.assertEqual(self.stage.row_fill_bytes, 4*48)

    def test_changed_shard_rejected_before_using_hits(self):
        self.run_stage()
        self.rows.identity = (0,0,0,0)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_stage()
        self.assertEqual(self.stage.row_hit_bytes, 0)

    def test_low_vram_head_admission_does_not_truncate_later_heads(self):
        owner = self.owner
        owner.fitq_resident_policy = "heads"
        owner.fitq_pread = True
        owner.fitq_row_bytes = 1024*48
        def bank(w):
            parts = [(str(self.path), 100*h, w, False) for h in range(16) for _ in range(2)]
            return NS(row_owner=owner, _file_parts=parts, _source_stat=self.path.stat())
        reader = object.__new__(ft.Reader)
        reader.gate, reader.down = bank(32), bank(16)
        reader._staging, reader._rows = self.stage, None
        reader._fds, reader.pool = {str(self.path):self.fd}, True
        with patch.object(ft, "_host_headroom", return_value=G):
            reader.set_head_routes(0, 256, [1]*256)
        self.assertEqual(len(reader._rows.table), 1024)
        self.assertEqual(reader._routes, {})
        self.assertFalse(any(reader._rows.saved.values()))
