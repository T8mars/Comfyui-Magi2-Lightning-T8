"""Queue the included examples against a loopback ComfyUI host.

By default, only submit the two reference previews and the local file status
check. Explicit --render requires a GPU host and the complete checkpoints.
"""
import argparse
import json
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
LORA_WORKFLOWS = (9, 10, 11, 12)
if __package__:
    from . import make_workflows, _workflow_cases
else:
    import make_workflows, _workflow_cases
RENDER_WORKFLOWS = make_workflows.RECOMMENDED


def example(number):
    if number in RENDER_WORKFLOWS:
        return make_workflows.example(number)
    return _workflow_cases.probe(number)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18793)
    parser.add_argument("--render", type=int, choices=RENDER_WORKFLOWS)
    parser.add_argument("--lora", action="store_true", help="Check the LoRA load chains in memory without sampling")
    parser.add_argument("--out", type=Path, default=ROOT / "verification")
    parser.add_argument("--timeout", type=int, default=6 * 3600)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    base = f"http://127.0.0.1:{args.port}/api/"
    client = requests.Session()
    client.trust_env = False

    def get(path, **kw):
        r = client.get(base + path, timeout=60, **kw)
        r.raise_for_status()
        return r

    def run(tag, graph):
        start = time.monotonic()
        response = client.post(base + "prompt", json={"prompt": graph}, timeout=120)
        if not response.ok:
            raise RuntimeError(f"Rejected {tag}: {response.text[:2000]}")
        pid = response.json()["prompt_id"]
        print(tag, pid, flush=True)
        while time.monotonic() - start < args.timeout:
            h = get("history/" + pid).json().get(pid)
            if h:
                break
            time.sleep(3 if args.render else 0.5)
        else:
            raise TimeoutError(f"Check the ComfyUI queue for {pid}. The job may still be running.")
        h["wall_seconds_including_queue"] = round(time.monotonic() - start, 3)
        (args.out / (tag + ".json")).write_text(json.dumps(h, ensure_ascii=False, indent=2), encoding="utf-8")
        print(tag, h["status"]["status_str"], h["wall_seconds_including_queue"], flush=True)
        if h["status"]["status_str"] != "success":
            raise RuntimeError(str(h["status"]["messages"][-1])[:1200])
        if args.render and "7" not in h["outputs"]:
            raise RuntimeError("SaveVideo has no UI output. Check the job history and output folder.")
        if not args.render and "15" in h["outputs"]:
            item = h["outputs"]["15"]["images"][0]
            (args.out / (tag + ".png")).write_bytes(get("view", params=item).content)
        return h

    info = get("object_info").json()
    print("T8 nodes", len([n for n in info if n.startswith("T8MAGI2")]))
    for i in (0, 8, *RENDER_WORKFLOWS):
        for node in example(i).values():
            if node["class_type"] not in info:
                raise RuntimeError("Missing ComfyUI node " + node["class_type"])
    if args.render:
        devices = get("system_stats").json()["devices"]
        if not any(d["type"] == "cuda" for d in devices):
            raise RuntimeError("Choose a CUDA ComfyUI instance to render.")
        run(f"render-{args.render:02d}", example(args.render))
    else:
        run("comfy-00", example(0))
        run("comfy-04", {k: v for k, v in example(4).items() if int(k) in (8, 9, 10, 11, 13, 14, 15, 16)})
        run("comfy-progress", example(8))
        if args.lora:
            for number in LORA_WORKFLOWS:
                graph = {k:v for k,v in example(number).items() if int(k) in (1,2,22,23,24)}
                history = run(f"lora-{number:02d}", graph)
                report = json.loads(history["outputs"]["24"]["text"][0])
                if report.get("total_targets") != 144:
                    raise RuntimeError(f"Incomplete DMD2 coverage: {report}")


if __name__ == "__main__":
    main()
