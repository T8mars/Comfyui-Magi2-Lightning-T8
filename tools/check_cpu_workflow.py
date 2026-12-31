"""Validate local media and build the reference preview in memory.

Run from a Python environment containing ComfyUI's dependencies:
    python tools/check_cpu_workflow.py --comfy-root PATH --input-dir PATH

The input folder should contain aviator.jpg and fox.jpg, or override them with
--image and --second. To also exercise the video and audio reference branch, supply
--video motion.mp4 --audio sound.wav. No server, checkpoints or video render.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from ._workflow_cases import probe
else:
    from _workflow_cases import probe
PREVIEW = {
    "LoadImage", "LoadVideo", "LoadAudio", "T8MAGI2MultiReference",
    "T8MAGI2ReferencePrompt", "T8MAGI2ReferencePreview", "PreviewAny", "PreviewImage",
}


def run(number, args, registry, validate):
    graph = probe(number)
    if number == "04":
        graph = {k: v for k, v in graph.items() if v["class_type"] in PREVIEW and k != "20"}
        graph["9"]["inputs"]["file"] = args.video
        graph["10"]["inputs"]["audio"] = args.audio
    else:
        graph["9"]["inputs"]["image"] = args.second
    graph["8"]["inputs"]["image"] = args.image
    if any(op["class_type"] not in PREVIEW for op in graph.values()):
        raise ValueError("Only reference preview nodes are permitted in this smoke test.")
    ok, error, outputs, node_errors = asyncio.run(validate("t8-" + number, graph, None))
    if not ok or node_errors:
        raise ValueError((error, node_errors))
    print("Probe", number, "reference outputs", sorted(outputs))
    results = {}
    for uid, op in graph.items():
        kind = op["class_type"]
        cls = registry[kind]
        values = {k: results[v[0]][v[1]] if isinstance(v, list) else v for k, v in op["inputs"].items()}
        if kind == "PreviewImage":
            # This terminal node normally writes a temporary PNG. Check its input instead.
            sheet = values["images"]
            if sheet.device.type != "cpu" or sheet.ndim != 4 or sheet.shape[-1] != 3:
                raise ValueError("Expected a CPU IMAGE preview.")
            print("PreviewImage input", tuple(sheet.shape), sheet.device)
            continue
        if kind in ("LoadAudio", "LoadVideo"):
            result = cls.execute(**values).result
        else:
            result = getattr(cls(), cls.FUNCTION)(**values)
        if isinstance(result, dict):
            print(*result["ui"]["text"])
            result = result["result"]
        results[uid] = result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--image", default="aviator.jpg")
    parser.add_argument("--second", default="fox.jpg")
    parser.add_argument("--video")
    parser.add_argument("--audio")
    args = parser.parse_args()
    if bool(args.video) != bool(args.audio):
        parser.error("Pass --video and --audio together.")
    comfy_root = args.comfy_root.resolve()
    input_dir = (args.input_dir or comfy_root / "input").resolve()
    if not (comfy_root / "execution.py").is_file() or not input_dir.is_dir():
        parser.error("Check the ComfyUI root and input directories.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(comfy_root))
    sys.argv = [sys.argv[0], "--cpu", "--disable-all-custom-nodes"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfyui_version
    import folder_paths
    import torch
    folder_paths.set_input_directory(str(input_dir))
    import nodes
    import execution
    from comfy_extras.nodes_preview_any import PreviewAny

    spec = importlib.util.spec_from_file_location("t8_preview_test", ROOT / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    registry = nodes.NODE_CLASS_MAPPINGS
    registry.update(package.NODE_CLASS_MAPPINGS)
    registry["PreviewAny"] = PreviewAny
    print("ComfyUI", comfyui_version.__version__, "torch", torch.__version__, "--cpu")
    run("00", args, registry, execution.validate_prompt)
    if args.video:
        from comfy_extras.nodes_audio import LoadAudio
        from comfy_extras.nodes_video import LoadVideo
        registry.update(LoadVideo=LoadVideo, LoadAudio=LoadAudio)
        run("04", args, registry, execution.validate_prompt)


if __name__ == "__main__":
    main()
