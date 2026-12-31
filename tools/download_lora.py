"""Download the revised DMD2 v3 or experimental v4. Never replace a local adapter."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from .download_int4 import transfer
else:
    sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
    from download_int4 import transfer

if __package__ and "." in __package__:
    from ..backend import t8_dmd
else:
    from backend import t8_dmd

REVISION = "bfa42368ea1f95ad3432900b1d54d5f15e555e54"
REPO = "Alissonerdx/MAGI-2-ComfyUI"
NAME = t8_dmd.G0042
ENTRY = dict(path=NAME, repo=REPO, source="loras/" + NAME, revision=REVISION,
             size=113280072,
             sha256="585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091")
VERSIONS = {
    "v3": ENTRY,
    "v4": dict(path=t8_dmd.G0120, repo=REPO, source="loras/" + t8_dmd.G0120,
               revision=REVISION, size=240699960,
               sha256="e198caa3ecdb6d060848178d4d678e0f052827eafc632502df1edb4aa67b990c"),
}


def destination(folder, version):
    entry = VERSIONS[version]
    path = folder / entry["path"]
    if path.resolve() != path or not path.is_relative_to(folder):
        raise ValueError(f"Unsafe LoRA path {path}")
    if version == "v3" and path.is_file() and t8_dmd.is_original(path):
        entry = dict(entry, path=t8_dmd.CLEAN_NAME)
        print(f"Keeping original g0042. Select {entry['path']} for the revised file.")
    if (folder / entry["path"]).resolve() != folder / entry["path"]:
        raise ValueError("Unsafe destination for corrected adapter")
    return entry


def verify(folder, entry):
    result = folder / entry["path"]
    if (not result.is_file() or result.stat().st_size != entry["size"] or
            t8_dmd.digest(result) != entry["sha256"]):
        raise IOError(f"Missing or mismatched adapter. Check {result}")
    print(result, entry["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT.parents[1] if ROOT.parent.name == "custom_nodes" else ROOT
    parser.add_argument("--loras-dir", type=Path, default=base / "models/loras")
    parser.add_argument("--version", choices=("v3", "v4", "both"), default="v3")
    parser.add_argument("--verify-only", action="store_true", help="Check local files offline")
    args = parser.parse_args()
    folder = args.loras_dir.resolve()
    versions = list(VERSIONS) if args.version == "both" else [args.version]
    if args.verify_only:
        for v in versions:
            verify(folder, destination(folder, v))
        return
    work = folder / ".t8-download"
    if not work.resolve().is_relative_to(folder):
        raise ValueError("Unsafe download folder")
    work.mkdir(exist_ok=True, parents=True)
    with FileLock(str(work / "dmd2.lock"), timeout=0), ThreadPoolExecutor(max_workers=6) as workers:
        for v in versions:
            entry = destination(folder, v)
            transfer(folder, entry, workers, 8)
            verify(folder, entry)


if __name__ == "__main__":
    main()
