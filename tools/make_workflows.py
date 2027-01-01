"""Validate the shipped canvases or export their ComfyUI API prompts.

    python tools/make_workflows.py
    python tools/make_workflows.py --api-dir exported_api

API copies stay outside example_workflows so ComfyUI shows one entry per task.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "example_workflows"
RECOMMENDED = (82, 83, 86, 91, 97, 98, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113)


def canvases():
    paths = sorted(ROOT.rglob("*.json"), key=lambda p: int(p.stem.split("_")[0]))
    if (tuple(int(p.stem.split("_")[0]) for p in paths) != RECOMMENDED or
            any(p.parent != ROOT for p in paths)):
        raise ValueError("Expected exactly one canvas per recommended workflow")
    for p in paths:
        yield p, json.loads(p.read_text(encoding="utf-8"))


def as_prompt(canvas):
    """Resolve linked inputs without changing node names, widget keys or enum values."""
    edges = {i: (src, slot, dest, port) for i, src, slot, dest, port, _ in canvas["links"]}
    result = {}
    for node in canvas["nodes"]:
        if node["type"] == "MarkdownNote":
            continue
        if node["mode"] != 0:
            raise ValueError("Recommended workflows must use active nodes")
        named = node["widgets_values_named"]
        if list(named.values()) != node["widgets_values"]:
            raise ValueError(f"Out-of-date widget names in node {node['id']}")
        args = {k: v for k, v in named.items() if k not in ("upload", "control_after_generate")}
        for index, port in enumerate(node["inputs"]):
            if port["link"] is None:
                continue
            src, slot, dest, inp = edges[port["link"]]
            if (dest, inp) != (node["id"], index):
                raise ValueError(f"Broken link in node {node['id']}")
            args[port["name"]] = [str(src), slot]
        result[str(node["id"])] = {"class_type": node["type"], "inputs": args}
    return result


def example(number):
    graph, = (canvas for path, canvas in canvases() if path.name.startswith(f"{number}_"))
    return as_prompt(graph)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--api-dir", type=Path, help="Export API prompts outside example_workflows")
    target = cli.parse_args().api_dir
    if target is not None:
        if target.resolve().is_relative_to(ROOT.resolve()):
            cli.error("Keep API files outside the ComfyUI template folder")
        target.mkdir(exist_ok=True, parents=True)
    for path, canvas in canvases():
        api = as_prompt(canvas)
        if target is not None:
            (target / path.name).write_text(json.dumps(api, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8", newline="\n")
        print(path.name, len(api), "nodes")


if __name__ == "__main__":
    main()
