# SPDX-License-Identifier: Apache-2.0
"""Exact identities for the optional, separately distributed MAGI-2 DMD2 files."""
from hashlib import sha256
from pathlib import Path

G0042 = "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
G0120 = "magi2_dmd2_v4_4-6step_WIP_g0120.safetensors"
CLEAN_NAME = G0042.removesuffix(".safetensors") + "_clean.safetensors"
ORIGINAL_SIZE = 184062856
ORIGINAL_HASH = "74458244d1ef03e08453a5a26ceae137680c7c410ec4fb2eded40d55d7672da6"
EDGE_LAYERS = (0, 1, 38, 39)
EDGE_PREFIXES = tuple(f"block.layers.{i}." for i in EDGE_LAYERS)


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def is_original(path):
    """Only the first g0042 release is safe to correct by dropping 32 tensors."""
    return Path(path).stat().st_size == ORIGINAL_SIZE and digest(path) == ORIGINAL_HASH
