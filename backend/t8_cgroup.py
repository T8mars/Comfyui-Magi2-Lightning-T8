# SPDX-License-Identifier: Apache-2.0
"""Bound Linux host caches by the current memory cgroup and visible ancestors."""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path, PurePosixPath

ROOT = Path("/sys/fs/cgroup")


def _read(path):
    try:
        return path.read_text(encoding="utf-8", errors="surrogateescape").strip()
    except OSError:
        return ""


def _number(value):
    if value.isascii() and value.isdecimal() and len(value) <= 24:
        return int(value)
    return None


def _unescape(value):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value)


def _mounts(text):
    for line in text.splitlines():
        left, sep, right = line.partition(" - ")
        fields, kind = left.split(), right.split()
        if not sep or len(fields) < 5 or len(kind) < 3:
            continue
        if kind[0] == "cgroup2":
            version = 2
        elif kind[0] == "cgroup" and "memory" in kind[2].split(","):
            version = 1
        else:
            continue
        yield version, PurePosixPath(_unescape(fields[3])), Path(_unescape(fields[4]))


def _groups(root, membership, mounts):
    """Resolve delegated mounts, private namespaces and conventional v1/v2 roots."""
    paths = {}
    for line in membership.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, location = parts
        if hierarchy == "0" and not controllers:
            paths[2] = PurePosixPath(location)
        elif "memory" in controllers.split(","):
            paths[1] = PurePosixPath(location)
    targets = list(_mounts(mounts))
    for version, default in ((2, root), (1, root / "memory")):
        if not any(v == version and p == default for v, _, p in targets):
            targets.append((version, PurePosixPath("/"), default))
    seen = set()
    for version, origin, mount in targets:
        if not mount.is_absolute() or ".." in mount.parts:
            continue
        group = paths.get(version, PurePosixPath("/"))
        if not group.is_absolute() or ".." in group.parts:
            group = PurePosixPath("/")
        # A private namespace may expose "/" even if mountinfo shows the
        # original host path. Never follow a membership above the mount.
        relative = group.relative_to(origin) if group.is_relative_to(origin) else group.relative_to("/")
        path = mount.joinpath(*relative.parts)
        while True:
            key = version, path
            if key not in seen:
                seen.add(key)
                yield key
            if path == mount:
                break
            path = path.parent


@lru_cache(maxsize=8)
def _process_groups(pid, membership):
    # Cache only layout. Limits, memory.current and reclaimable bytes must be
    # sampled again on every admission and at the boundary between steps.
    return tuple(_groups(ROOT, membership, _read(Path("/proc/self/mountinfo"))))


def _headroom(path, version):
    if version == 2:
        limits = ("memory.max", "memory.high")
        used, prefix = "memory.current", ""
    else:
        limits = ("memory.limit_in_bytes",)
        used, prefix = "memory.usage_in_bytes", "total_"
    bounds = []
    for key in limits:
        raw = _read(path / key)
        if raw and raw != "max":
            n = _number(raw)
            if n is None:
                return 0
            if n < 1 << 60:  # cgroup v1 represents unlimited as page-aligned LONG_MAX.
                bounds.append(n)
    if not bounds:
        return None
    current = _number(_read(path / used))
    if current is None:
        return 0
    counters = {}
    for line in _read(path / "memory.stat").splitlines():
        fields = line.split()
        if len(fields) == 2:
            counters[fields[0]] = _number(fields[1]) or 0
    # Both file lists can hold clean model weights. Leave room for pages
    # which still need I/O, especially on a busy shared volume. Counters
    # may be sampled at slightly different times, so clamp the estimate.
    files = sum(counters.get(prefix + state + "_file", 0) for state in ("inactive", "active"))
    dirty_prefix = "file_" if version == 2 else "total_"
    pending = sum(counters.get(dirty_prefix + state, 0) for state in ("dirty", "writeback"))
    reclaimable = max(0, files - pending)
    return max(0, min(bounds) - current + min(current, reclaimable))


def available(root=ROOT, *, membership=None, mounts=""):
    root = Path(root)
    if root == ROOT and membership is None:
        groups = _process_groups(os.getpid(), _read(Path("/proc/self/cgroup")))
    else:
        groups = _groups(root, membership or "", mounts)
    limits = (_headroom(path, version) for version, path in groups)
    return min((left for left in limits if left is not None), default=None)
