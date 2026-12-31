# SPDX-License-Identifier: Apache-2.0
"""Read-only CPU check of the FITQ expert cache on a Linux host or container."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from backend import t8_fitq, t8_fitq_linux, weights

COUNT = 8
GIB = 1024**3


def probe(path):
    """Compare two real, independent reads of head 0 with its cached bytes."""
    if not sys.platform.startswith("linux") or weights._LIBC_PREAD is None:
        raise RuntimeError("Linux with a 64-bit pread implementation is required")
    path = Path(path)
    if path.is_dir():
        path = path / "moe_layer_02.safetensors"
    with path.open("rb") as f:
        fd = f.fileno()
        identity = t8_fitq_linux._identity(fd)
        offsets = weights._tensor_offsets(str(path), *identity[2:]) or {}
        planes = []
        for name in ("w13", "w2"):
            start, end = offsets.get(f"block.layers.2.mlp.heads.0.{name}.streams", (0, 0))
            stride, remainder = divmod(end - start, 256)
            if remainder or not 0 < stride <= 2**20:
                raise ValueError("Expected a layer-02 FITQ shard with 256 rows per head")
            f.seek(start)
            data = f.read(stride * COUNT)
            if len(data) != stride * COUNT:
                raise ValueError("Short reference read")
            planes.append((start, stride, data))
        strides = tuple(p[1] for p in planes)
        if strides[0] == strides[1]:
            raise ValueError("Unexpected FITQ plane widths")
        rows = t8_fitq.HeadRows(list(range(COUNT)), [(p[0],)*16 for p in planes],
                               identity, strides=strides)
        stage = weights.PinnedStaging("linux_pread", ram_policy="fitq_stream")
        reads = []
        try:
            for _ in range(2):
                before = stage.direct_bytes
                for start, stride, original in planes:
                    slab = torch.empty(len(original), device="cpu", dtype=torch.uint8)
                    view = slab.view(COUNT, stride)
                    ok = t8_fitq_linux.read_rows(stage, slab, 0, view, fd, start,
                                               (rows, 0), None, stage._get_copy_pool())
                    if not ok or slab.numpy().tobytes() != original:
                        raise RuntimeError("FITQ read / cache mismatch")
                reads.append(stage.direct_bytes - before)
            if reads != [rows.size, 0] or stage.row_hit_bytes != rows.size:
                raise RuntimeError(f"FITQ cache did not reuse both planes, reads={reads}")
            return dict(backend="linux_pread", rows=COUNT, pread_bytes=reads,
                        hit_bytes=stage.row_hit_bytes, identical=True)
        finally:
            stage.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="FITQ directory or moe_layer_02.safetensors")
    args = parser.parse_args()
    try:
        result = probe(args.model)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"FITQ check failed: {exc}\n")
    bound = weights._container_available()
    result.update(available_gib=round(weights._available_ram() / GIB, 2),
                  cgroup_headroom_gib=None if bound is None else round(bound / GIB, 2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
