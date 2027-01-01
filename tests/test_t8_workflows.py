"""Template checks without checkpoints, ComfyUI, network access or CUDA."""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import UUID


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / "example_workflows"


def load(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


builder = load("_t8_workflow_builder", ROOT / "tools" / "_workflow_cases.py")
recommended = load("_t8_workflow_api", ROOT / "tools" / "make_workflows.py")
package = load("_t8_workflow_plugin", ROOT / "__init__.py")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pairs():
    for args in builder.EXAMPLES:
        yield args[1], *builder.build(*args)


def all_pairs():
    yield from pairs()
    for path, graph in recommended.canvases():
        yield path.stem, graph, recommended.as_prompt(graph)


class WorkflowTests(unittest.TestCase):
    def test_prompt_list_shares_references_and_validates_slots(self):
        import torch
        from _t8_workflow_plugin import nodes
        from _t8_workflow_plugin.backend import t8_prompt_batch, references
        refs = references.append_image_references(torch.zeros(1, 32, 32, 3))
        latent = references.ReferenceLatents(images=[torch.zeros(48, 1, 2, 2)])
        encode = package.NODE_CLASS_MAPPINGS["T8MAGI2PromptList"]().encode
        lines = "  围绕@图1\n\n跟随@参考1"
        with self.assertRaisesRegex(ValueError, "一起接入"):
            encode("auto", lines, refs)
        with self.assertRaisesRegex(ValueError, "数量或类型"):
            encode("auto", lines, refs, references.ReferenceLatents())
        with self.assertRaisesRegex(ValueError, "未连接"):
            encode("auto", "@图2\n@图1", refs, latent)
        utility = SimpleNamespace(ProgressBar=lambda n: SimpleNamespace(update_absolute=lambda *a: None))
        features = (torch.zeros(3, 5120), torch.ones(5, 5120))
        with patch.dict(sys.modules, {"comfy.utils":utility, "comfy":SimpleNamespace(utils=utility)}), \
                patch.object(nodes, "_prepare", return_value=("cpu", lambda: None)), \
                patch.object(nodes,"_path",return_value=ROOT),patch.object(nodes,"_text_roots",return_value=[]), \
                patch.object(t8_prompt_batch,"encode",return_value=features) as run:
            packed, = encode("auto", lines, refs, latent)
        self.assertEqual(run.call_args.args[1], ("  围绕ref_1", "跟随ref_1"))
        self.assertIs(run.call_args.kwargs["references"], refs)
        self.assertEqual(len(packed.items), 2)
        for i, (embeds, item) in enumerate(packed.items):
            self.assertIs(item, latent)
            self.assertIs(embeds, features[i])

    def test_only_recommended_canvases_are_installed(self):
        paths = list(recommended.canvases())
        numbers = (82, 83, 86, 91, 97, 98, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113)
        self.assertEqual(len(paths), len(numbers))
        self.assertEqual(len({UUID(g["id"]) for _, g in paths}), len(numbers))
        self.assertEqual(len({recommended.as_prompt(g)["7"]["inputs"]["filename_prefix"]
                              for _, g in paths}), len(numbers))
        for number, (p, graph) in zip(numbers, paths):
            with self.subTest(number=number):
                self.assertTrue(p.name.startswith(f"{number}_"))
                self.assertEqual(p.parent, WORKFLOWS)
                api = recommended.example(number)
                self.assertEqual(api["1"]["inputs"]["io_profile"], "auto_nvme")
                self.assertTrue(api["1"]["inputs"]["prefetch"])
                self.assertEqual(api["27"]["inputs"]["expert_policy"], "full")
                if number < 104:
                    tier, model = "低显存极速版", "MAGI-2-FITQ/1.35bpw"
                    self.assertEqual(api["1"]["inputs"]["vram_cache_gb"], 0)
                elif number < 112:
                    tier, model = "均衡版", "MAGI-2-FITQ/2.25bpw"
                else:
                    tier, model = "质量版", "MAGI-2-INT4-ConvRot"
                self.assertIn(tier, p.name)
                self.assertIn(tier, graph["groups"][0]["title"])
                self.assertEqual(api["2"]["inputs"]["model"], model)
                self.assertEqual(api["27"]["inputs"]["ram_policy"] == "fitq_auto",
                                 number in (97, 98, 102, 103, 108, 109, 110, 111))
                self.assertEqual(api["6"]["inputs"]["fps"], ["5", 4])
                if number != 103:
                    for op in api.values():
                        if "LoRA" in op["class_type"]:
                            self.assertIn(number, (86, 106))
                            self.assertEqual(op["inputs"]["strength"], 0)
                for n in graph["nodes"]:
                    self.assertRegex(n["title"], r"[一-龥]")
                    for port in n["inputs"] + n["outputs"]:
                        self.assertRegex(port["label"], r"[一-龥]")
                if number == 102:
                    self.assertEqual(api["4"]["inputs"]["selected_outputs"], "1, 2, 3")
                    self.assertEqual(api["4"]["inputs"]["step_counts"], "8, 16, 25")
                elif number == 103:
                    from backend.t8_dmd import G0120
                    self.assertEqual(api["22"]["class_type"], "T8MAGI2NativeLoRA")
                    self.assertEqual(api["22"]["inputs"], dict(model=["2", 0], lora_name=G0120,
                                                               strength=1., strict=True))
                    self.assertEqual(api["23"]["inputs"]["source"], ["22", 1])
                    self.assertEqual(api["3"]["inputs"]["clip"], ["2", 1])
                    self.assertIn("横踢", api["3"]["inputs"]["text"])
                    self.assertEqual(api["4"]["inputs"], dict(width=848, height=480,
                                     seconds=5., fps=20., steps=6, seed=42, acceleration="full",
                                     model=["22", 0], positive=["3", 0]))
                    self.assertEqual(api["1"]["inputs"]["ram_cache_gb"], -1)
                    self.assertEqual(api["1"]["inputs"]["attention"], "sage_fine")
                    self.assertEqual(api["42"]["inputs"]["experts"], "int8")
                elif number == 110:
                    args = api["4"]["inputs"]
                    self.assertEqual(args["layout"], "per_shot")
                    self.assertEqual(args["step_counts"], "8, 8, 8")
                    self.assertEqual(args["selected_outputs"], "1, 2, 3")
                    self.assertEqual(len(api["3"]["inputs"]["prompts"].splitlines()), 3)
                elif number in (112, 113):
                    self.assertEqual(api["2"]["inputs"]["swap"], ["27", 0])
                    self.assertEqual(api["4"]["inputs"]["model"], ["2", 0])
                    self.assertEqual(api["4"]["inputs"]["steps"], 10 if number == 112 else 16)
                    self.assertEqual(api["4"]["inputs"]["acceleration"], "full")
                    self.assertEqual(api["1"]["inputs"]["int4_kernel"], "aligned")
                    self.assertEqual(api["1"]["inputs"]["attention"], "sage_fine")
                    self.assertEqual(api["27"]["inputs"]["ram_policy"], "standard")
                    self.assertIn("倒茶" if number == 112 else "横踢", api["3"]["inputs"]["text"])
                    self.assertFalse(any("FITQ" in n["class_type"] or "LoRA" in n["class_type"]
                                         for n in api.values()))
                elif number in (86, 106):
                    self.assertEqual(api["45"]["inputs"]["steps"], 8)
                    self.assertEqual(api["22"]["inputs"]["strength"], 0)
                    for uid in ("8", "9"):
                        self.assertTrue((ROOT / "sample_inputs" / api[uid]["inputs"]["image"]).is_file())
                else:
                    self.assertEqual(api["4"]["inputs"]["steps"], 8)
                    self.assertEqual(api["4"]["inputs"]["seconds"],
                                     3 if number in (91, 107) else 10 if number in (83, 98, 105, 109) else 5)

    def test_balanced_templates_pair_with_their_original_scenes(self):
        for base, number in zip((82, 83, 86, 91, 97, 98, 102, 103), range(104, 112)):
            with self.subTest(number=number):
                original = recommended.example(base)
                graph = recommended.example(number)
                self.assertEqual(original["3"], graph["3"])
                for key in ("width", "height", "seconds", "fps"):
                    self.assertEqual(original["4"]["inputs"][key], graph["4"]["inputs"][key])
                if number == 110:
                    continue  # Multi-shot sampling uses native projections and its own step list.
                precision = graph["47" if number == 106 else "42"]["inputs"]
                self.assertEqual((precision["dense"], precision["experts"], precision["window"]),
                                 ("int8", "int8", "middle"))
                if number != 106:
                    self.assertEqual(graph["4"]["inputs"]["acceleration"], "full")

    def test_layout_and_links(self):
        for mode, graph, api in all_pairs():
            with self.subTest(mode=mode):
                by_id = {node["id"]: node for node in graph["nodes"]}
                self.assertEqual(len(by_id), len(graph["nodes"]))
                self.assertEqual(graph["last_node_id"], max(by_id))
                self.assertEqual(set(api), {str(i) for i, n in by_id.items() if n["type"] != "MarkdownNote"})
                for a, b in combinations(by_id.values(), 2):
                    self.assertTrue(any(
                        first["pos"][axis] + first["size"][axis] + padding <= second["pos"][axis]
                        for first, second in ((a, b), (b, a)) for axis, padding in ((0, 15), (1, 55))
                    ), f'Overlap: {a["title"]} / {b["title"]}')
                links = {row[0]: row[1:] for row in graph["links"]}
                self.assertEqual(len(links), len(graph["links"]))
                self.assertEqual(max(links), graph["last_link_id"])
                used, emitted = [], []
                for uid, op in api.items():
                    node = by_id[int(uid)]
                    self.assertEqual(node["type"], op["class_type"])
                    widgets = node["widgets_values_named"]
                    self.assertEqual(node["widgets_values"], list(widgets.values()))
                    expected = {k: v for k, v in widgets.items() if k not in ("upload", "control_after_generate")}
                    for slot, port in enumerate(node["inputs"]):
                        if port["link"] is None:
                            self.assertEqual(port["shape"], 7)
                            continue
                        used.append(port["link"])
                        src, out, dest, dst, dtype = links[port["link"]]
                        self.assertEqual((dest, dst), (node["id"], slot))
                        self.assertIn(port["type"], (dtype, "*"))
                        self.assertLess(by_id[src]["order"], node["order"])
                        if port["name"] in widgets:
                            self.assertEqual(port["widget"], {"name": port["name"]})
                        expected[port["name"]] = [str(src), out]
                    for slot, port in enumerate(node["outputs"]):
                        for link in port["links"] or []:
                            emitted.append(link)
                            self.assertEqual(links[link][:2], [node["id"], slot])
                            self.assertEqual(links[link][-1], port["type"])
                    self.assertEqual(expected, op["inputs"])
                self.assertCountEqual(used, list(links))
                self.assertCountEqual(emitted, list(links))

    def test_t8_live_schema(self):
        # Preserve dropdown discovery behavior without opening actual model paths.
        reader=package.nodes.MAGI2RefModLoader._reader()
        def installed(kind):
            if kind == "model":
                return dict.fromkeys(("MAGI-2-INT4-ConvRot", "MAGI-2-FITQ/2.25bpw", "MAGI-2-FITQ/1.35bpw"))
            if kind == "text_encoder":
                return {"Qwen3.5-27B-Q4_K_M.gguf": None}
            return {}
        from backend.t8_dmd import G0042, G0120
        folders = SimpleNamespace(get_filename_list=lambda kind: [G0042, G0120] if kind == "loras" else [])
        with patch.dict(sys.modules, {"folder_paths": folders}), \
             patch.object(package.nodes, "_models", side_effect=installed), \
             patch.object(reader,"names",return_value=["T8_aviator_fox.safetensors"]):
            for mode, graph, api in all_pairs():
                for n in graph["nodes"]:
                    if not n["type"].startswith("T8"):
                        continue
                    with self.subTest(mode=mode, node=n["type"]):
                        cls = package.NODE_CLASS_MAPPINGS[n["type"]]
                        fields = cls.INPUT_TYPES()
                        schema = {**fields["required"], **fields.get("optional", {})}
                        values = api[str(n["id"])]["inputs"]
                        self.assertLessEqual(set(fields["required"]), set(values))
                        self.assertLessEqual(set(values), set(schema))
                        self.assertEqual(tuple(s["type"] for s in n["outputs"]), cls.RETURN_TYPES)
                        widgets, ports = [], []
                        for key, (dtype, *_) in schema.items():
                            if isinstance(dtype, list) or dtype in ("STRING", "INT", "FLOAT", "BOOLEAN"):
                                widgets.append(key)
                                if key == "seed":
                                    widgets.append("control_after_generate")
                                if isinstance(dtype, list):
                                    self.assertIn(values[key], dtype)
                            else:
                                ports.append((key, dtype))
                        self.assertEqual(list(n["widgets_values_named"]), widgets)
                        self.assertEqual([(p["name"], p["type"]) for p in n["inputs"] if "widget" not in p], ports)
                        if n["type"] in ("T8MAGI2BatchSampler", "T8MAGI2ShotSampler", "T8MAGI2NativeShotSampler", "T8MAGI2NativeBatchSampler", "T8MAGI2MixedStepSampler"):
                            self.assertEqual(tuple(cls.OUTPUT_IS_LIST), (True, False))

    def test_generation_paths(self):
        for mode, _, api in pairs():
            with self.subTest(mode=mode):
                if mode == "progress":
                    self.assertEqual(api["1"]["class_type"], "T8MAGI2Status")
                    self.assertEqual(api["2"]["inputs"]["source"], ["1", 0])
                    continue
                if mode == "make_refmod":
                    self.assertEqual(api["20"]["class_type"], "T8MAGI2ExportRefMod")
                    self.assertIs(api["20"]["inputs"]["enabled"],False)
                    self.assertEqual(api["19"]["inputs"]["references"],api["20"]["inputs"]["references"])
                    self.assertEqual(api["20"]["inputs"]["ref_latents"],["19",0])
                    self.assertEqual(api["21"]["inputs"]["source"],["20",0])
                    self.assertFalse(any("Sampler" in n["class_type"] for n in api.values()))
                    continue
                if mode == "check":
                    self.assertEqual({n["class_type"] for n in api.values()}, {
                        "LoadImage", "T8MAGI2MultiReference", "T8MAGI2ReferencePrompt",
                        "T8MAGI2ReferencePreview", "PreviewImage", "PreviewAny",
                    })
                    continue
                inputs = {int(k): v["inputs"] for k, v in api.items()}
                if mode in builder.RAPID:
                    fmt,seconds,ram,vram=builder.RAPID[mode]
                    self.assertEqual(inputs[1]["attention"],"sage_fine")
                    self.assertTrue(inputs[1]["prefetch"])
                    self.assertEqual((inputs[1]["ram_cache_gb"],inputs[1]["vram_cache_gb"]),(ram,vram))
                    self.assertEqual(inputs[27],dict(swap=["1",0],expert_policy="full",io_window="wide256",
                                                      ram_policy="fitq_stream" if vram==0 else "hot_rows",
                                                      projection_policy="per_clip"))
                    self.assertEqual(inputs[2]["model"],"MAGI-2-FITQ/2.25bpw" if fmt=="fitq" else "MAGI-2-INT4-ConvRot")
                    self.assertFalse(inputs[2]["keep_cache"])
                    self.assertEqual(inputs[3],dict(clip=["2",1],text=builder.TEA_PROMPT))
                    self.assertEqual(api["4"]["class_type"],"T8MAGI2NativeSampler")
                    self.assertEqual(inputs[4],dict(model=["2",0],positive=["3",0],width=848,height=480,
                                                     seconds=seconds,fps=20.,steps=8,seed=42,acceleration="full"))
                    self.assertEqual(inputs[5]["samples"],["4",0])
                    self.assertEqual(inputs[6]["fps"],["5",4])
                    self.assertEqual(inputs[7]["video"],["6",0])
                    self.assertEqual(inputs[20]["source"],["4",1])
                    self.assertFalse(any("lora" in n["class_type"].lower() for n in api.values()))
                    continue
                mixed=mode in ("host_steps_per_shot","host_steps_compare","host_step_sizes","host_step_reuse","host_step_groups","host_motion_pair","host_round_reuse")
                self.assertEqual(inputs[1]["int4_kernel"],"aligned" if mixed or mode in ("host_aligned_native8","ordered_aligned_four_native8","host_advanced_native8","host_ks_native8","host_action16","host_shot_seeds","host_refine10") else "auto")
                if mixed:
                    self.assertEqual(api["4"]["class_type"],"T8MAGI2MixedStepSampler")
                    expected = list(builder.ACTION_PROMPTS.values())
                    step_reuse=mode=="host_round_reuse"
                    paired=mode=="host_motion_pair" or step_reuse
                    if mode!="host_steps_compare" and not paired:
                        expected[0]=builder.NEXT_SHOTS[2]
                    self.assertEqual(inputs[3]["prompts"].splitlines(), expected)
                    self.assertEqual(inputs[4],dict(model=["2",0],shots=["3",0],width=256,height=144,
                        seconds=2.,fps=12.5,layout="compare" if mode=="host_steps_compare" or paired else "per_shot",
                        step_counts="16, 16" if paired else "8, 16, 25",seed=34761,
                        shot_sizes="512x288, -, -" if mode=="host_step_sizes" else "",selected_outputs="4" if step_reuse else "",
                        shot_cache_mib=64 if mode=="host_step_reuse" or step_reuse else 0,
                        reuse_steps=step_reuse,
                        shot_profiles="full, time_fidelity" if paired else "full, time_fidelity, time_feedback" if mode=="host_step_groups" else ""))
                    self.assertEqual(inputs[3].get("prompt_cache"),["54",0]if mode=="host_step_reuse"or step_reuse else None)
                    self.assertEqual(inputs[27]["expert_policy"],"full")
                    self.assertEqual(inputs[27]["projection_policy"],"per_clip")
                    self.assertEqual(inputs[1]["attention"],"dense")
                    self.assertEqual(inputs[5]["samples"],["4",0])
                    self.assertEqual(inputs[6]["audio"],["29",0])
                    self.assertEqual(inputs[6]["images"],["28",0])
                    continue
                if mode=="host_refine10":
                    self.assertEqual(inputs[4]["steps"],8)
                    self.assertEqual((inputs[4]["width"],inputs[4]["height"]),(256,144))
                    self.assertEqual((inputs[30]["width"],inputs[30]["height"]),(512,288))
                    for key in ("positive","model","seconds","fps"):
                        self.assertEqual(inputs[4][key],inputs[30][key])
                    self.assertEqual(inputs[50],dict(samples=["4",0],images=["28",0],target=["30",1],
                                                     sigmas=["43",0],vae="Wan2.2_VAE.pth",tail_steps=2))
                    self.assertEqual(inputs[45],dict(noise=["42",0],guider=["30",0],sampler=["44",0],
                                                     sigmas=["50",1],latent_image=["50",0]))
                    self.assertEqual(inputs[43]["steps"],8)
                    self.assertEqual(inputs[29],dict(samples=["5",2],vae=["5",3]))
                    self.assertEqual(inputs[52]["samples"],["46",0])
                    self.assertEqual(inputs[6]["images"],["53",0])
                    self.assertEqual(inputs[6]["audio"],["29",0])
                    self.assertEqual(inputs[6]["fps"],["52",4])
                    continue
                if mode=="host_shot_seeds":
                    self.assertEqual(inputs[3]["prompts"].splitlines(),list(builder.SEEDED_SHOTS))
                    self.assertEqual(inputs[55],dict(shots=["3",0],seeds="997, 4017, 23815"))
                    self.assertEqual(api["55"]["class_type"],"T8MAGI2ShotSeeds")
                    self.assertEqual(api["4"]["class_type"],"T8MAGI2NativeShotSampler")
                    self.assertEqual(inputs[4],dict(model=["2",0],shots=["55",0],width=256,height=144,
                                                    seconds=2.,fps=12.5,steps=8,seed=997,acceleration="full"))
                    self.assertEqual(inputs[1]["ram_cache_gb"],20)
                    self.assertEqual(inputs[1]["attention"],"dense")
                    self.assertEqual(inputs[27]["expert_policy"],"full")
                    continue
                if mode=="host_action16":
                    self.assertEqual(api["2"]["class_type"],"T8MAGI2ComfyLoader")
                    self.assertEqual(api["3"]["class_type"],"T8MAGI2PromptList")
                    self.assertEqual(api["4"]["class_type"],"T8MAGI2NativeShotSampler")
                    self.assertEqual(inputs[3]["prompts"].splitlines(),list(builder.ACTION_PROMPTS.values()))
                    self.assertEqual(len(builder.ACTION_PROMPTS),3)
                    self.assertEqual(inputs[4],dict(model=["2",0],shots=["3",0],width=256,height=144,seconds=2.,
                                                   fps=12.5,steps=16,seed=34761,acceleration="full"))
                    self.assertEqual(inputs[27]["expert_policy"],"full")
                    self.assertEqual(inputs[1]["attention"],"dense")
                    self.assertEqual(inputs[5]["samples"],["4",0])
                    self.assertEqual(inputs[6]["audio"],["29",0])
                    self.assertEqual(inputs[6]["images"],["28",0])
                    continue
                if mode in ("host_ks_native8","host_ks_refs8"):
                    refs=mode=="host_ks_refs8"
                    self.assertEqual(api["4"]["class_type"],"T8MAGI2KSamplerPrepare")
                    self.assertEqual(api["45"]["class_type"],"KSampler")
                    self.assertEqual(inputs[4]["noise_mode"],"magi2")
                    self.assertEqual(inputs[4]["model"],["22" if refs else "2",0])
                    self.assertEqual(inputs[45],dict(model=["4",0],positive=["3",0],negative=["4",1],
                        latent_image=["4",2],steps=8,cfg=1.,seed=23803 if refs else 42,sampler_name="euler",
                        scheduler="normal",denoise=1.))
                    self.assertEqual(inputs[46],dict(model=["4",0],latent=["45",0]))
                    self.assertEqual(inputs[5]["samples"],["46",0])
                    self.assertEqual(inputs[20]["source"],["46",1])
                    self.assertEqual(inputs[27]["expert_policy"],"full")
                    if refs:
                        self.assertEqual(inputs[4]["ref_latents"],["19",0])
                        self.assertEqual(inputs[22]["strength"],0.)
                    continue
                if mode=="host_paired_refs10":
                    self.assertEqual(inputs[42],dict(seed=23803))
                    self.assertEqual(inputs[43],dict(model=["2",0],scheduler="normal",steps=10,denoise=1.))
                    self.assertEqual(inputs[44],dict(sampler_name="euler"))
                    self.assertEqual(inputs[45],dict(noise=["42",0],guider=["47",0],sampler=["44",0],
                                                     sigmas=["47",1],latent_image=["4",1]))
                    self.assertEqual(inputs[47],dict(guider=["4",0],sigmas=["43",0],
                                                     power=1.25,video_ratio_cap=0.,audio_ratio_cap=1.2))
                    self.assertEqual(inputs[4]["ref_latents"],["19",0])
                    self.assertEqual(inputs[46],dict(model=["2",0],latent=["45",0]))
                    self.assertEqual(inputs[5]["samples"],["46",0])
                    self.assertEqual(inputs[20]["source"],["46",1])
                    self.assertEqual(inputs[27]["expert_policy"],"full")
                    self.assertEqual(inputs[1]["attention"],"sage_av")
                    continue
                if mode in ("host_advanced_native8","host_advanced_refs8"):
                    dual = mode=="host_advanced_refs8"
                    model = ["22" if dual else "2",0]
                    self.assertEqual(inputs[3]["clip"],["2",1])
                    self.assertEqual(inputs[4]["model"],model)
                    self.assertEqual(inputs[4]["positive"],["3",0])
                    self.assertEqual(inputs[43],dict(model=model,scheduler="normal",steps=8,denoise=1.))
                    self.assertEqual(inputs[44],dict(sampler_name="euler"))
                    self.assertEqual(inputs[45],dict(noise=["42",0],guider=["4",0],sampler=["44",0],
                                                     sigmas=["43",0],latent_image=["4",1]))
                    self.assertEqual(inputs[46],dict(model=model,latent=["45",0]))
                    self.assertEqual(inputs[5]["samples"],["46",0])
                    self.assertEqual(inputs[20]["source"],["46",1])
                    self.assertEqual(inputs[42],dict(noise_seed=23803) if dual else dict(seed=42))
                    self.assertEqual(inputs[27]["expert_policy"],"full")
                    self.assertEqual(inputs[1]["attention"],"sage_fine" if dual else "dense")
                    if dual:
                        self.assertEqual(inputs[22]["strength"],0.)
                        self.assertEqual(inputs[4]["ref_latents"],["19",0])
                        self.assertEqual(inputs[2]["references"],inputs[19]["references"])
                    continue
                if mode in ("host_text_native8","host_refs_native8","host_hangar_native8","host_shots_native8","host_seeds_native8",
                            "host_aligned_native8","host_feedback_native8","host_raw_native8","host_av_native8",
                            "host_hadamard_native8","host_refmod_native8",
                            "host_fitq_native8","host_fitq_refs8","host_vision_refs8","host_media_refs8","host_hybrid_native8","host_hybrid_refs8"):
                    feedback=mode=="host_feedback_native8"
                    refmod=mode=="host_refmod_native8"
                    raw=mode=="host_raw_native8" or refmod
                    multi = refmod or mode in ("host_refs_native8","host_hangar_native8","host_seeds_native8","host_raw_native8",
                                     "host_av_native8","host_hadamard_native8","host_fitq_refs8","host_vision_refs8","host_media_refs8","host_hybrid_refs8")
                    fitq=mode.startswith("host_fitq_")
                    self.assertEqual(inputs[2]["model"],"MAGI-2-FITQ/2.25bpw" if fitq else "MAGI-2-INT4-ConvRot")
                    if mode in ("host_vision_refs8","host_media_refs8"):
                        self.assertEqual(inputs[2]["vision_cache"],["30",0])
                        self.assertEqual(inputs[30],dict(capacity_mib=128,revision=0))
                        self.assertEqual(inputs[19].get("vision_cache"),["30",0] if mode=="host_media_refs8" else None)
                    else:
                        self.assertNotIn("vision_cache",inputs[2])
                    expected={"host_text_native8":(256,144,2.,42),
                              "host_fitq_native8":(256,144,2.,42),
                              "host_fitq_refs8":(640,352,2.,23803),
                              "host_hybrid_native8":(256,144,2.,42),
                              "host_hybrid_refs8":(640,352,2.,23803),
                              "host_vision_refs8":(640,352,2.,23803),
                              "host_media_refs8":(640,352,2.,23803),
                              "host_feedback_native8":(256,144,2.,42),
                              "host_aligned_native8":(256,144,2.,42),
                              "host_shots_native8":(256,144,2.,42),
                              "host_seeds_native8":(640,352,2.,23803),
                              "host_refs_native8":(640,352,2.,23803),
                              "host_av_native8":(640,352,2.,23803),
                              "host_hadamard_native8":(640,352,2.,23803),
                              "host_refmod_native8":(640,352,2.,23803),
                              "host_raw_native8":(640,352,2.,23803),
                              "host_hangar_native8":(848,480,5.,80041)}[mode]
                    self.assertEqual(tuple(inputs[4][k]for k in ("width","height","seconds","seed")),expected)
                    self.assertEqual(inputs[4]["fps"],12.5)
                    self.assertEqual(inputs[27]["expert_policy"],"routing_high" if feedback else "full")
                    expected_attention={"host_av_native8":"sage_av", "host_hadamard_native8":"sage_av_hadamard"}
                    self.assertEqual(inputs[1]["attention"],expected_attention.get(mode,"sage_fine" if multi else "dense"))
                    if mode.startswith("host_hybrid_"):
                        self.assertEqual(inputs[2]["swap"],["48",0])
                        self.assertEqual(api["48"]["class_type"],"T8MAGI2FitqExperts")
                        self.assertEqual(inputs[48],dict(swap=["27",0],expert_model="MAGI-2-FITQ/2.25bpw",
                                                         int4_opening=0,int4_layers="",int4_priority="off"))
                    else:
                        self.assertEqual(inputs[2]["swap"],["27",0])
                    self.assertEqual(inputs[3]["clip"],["2",1])
                    self.assertEqual(inputs[4]["model"],["22" if raw else "2",0])
                    if raw:
                        self.assertEqual(inputs[22],{"model":["2",0],"lora_name":"（未选择）","strength":0.,"strict":True})
                        self.assertEqual(inputs[23]["source"],["22",1])
                    if mode=="host_shots_native8":
                        self.assertEqual(inputs[4]["shots"],["39",0])
                        self.assertEqual(inputs[39],{"positive":["38",0]})
                        for key,a,b in ((38,36,37),(36,3,33),(37,34,35)):
                            self.assertEqual(api[str(key)]["class_type"],"ConditioningCombine")
                            self.assertEqual(inputs[key],{"conditioning_1":[str(a),0],"conditioning_2":[str(b),0]})
                        for k in (3,33,34,35):
                            self.assertEqual(inputs[k]["clip"],["2",1])
                        self.assertEqual(len({inputs[k]["text"] for k in (3,33,34,35)}),4)
                    else:
                        self.assertEqual(inputs[4]["positive"],["3",0])
                    self.assertEqual(inputs[4]["steps"],8)
                    if mode=="host_seeds_native8":
                        self.assertEqual(inputs[4]["variants"],4)
                        self.assertEqual(api["4"]["class_type"],"T8MAGI2NativeBatchSampler")
                    self.assertEqual(inputs[4]["acceleration"],"time_feedback" if feedback else "full")
                    self.assertEqual(inputs[5]["samples"],["4",0])
                    self.assertEqual(inputs[28],{"samples":["5",0],"vae":["5",1]})
                    self.assertEqual(inputs[29],{"samples":["5",2],"vae":["5",3]})
                    self.assertEqual([inputs[6][k] for k in ("images","audio","fps")],[["28",0],["29",0],["5",4]])
                    self.assertEqual(inputs[7]["video"],["6",0])
                    self.assertEqual([v["class_type"] for v in api.values() if "lora" in v["class_type"].lower()],
                                     ["T8MAGI2NativeLoRA"] if raw else [])
                    if refmod:
                        self.assertNotIn(19,inputs)
                        self.assertEqual(inputs[11],dict(refmod="T8_aviator_fox.safetensors",picks="",position="append"))
                        for i in (2,13,14):
                            self.assertEqual(inputs[i]["references"],["11",0])
                        self.assertEqual(inputs[3]["text"],["13",0])
                        self.assertEqual(inputs[4]["ref_latents"],["11",1])
                        self.assertEqual(inputs[17]["source"],["11",2])
                    elif multi:
                        self.assertEqual(inputs[19]["image_budget"],"original")
                        for i in (2,13,14,19):
                            self.assertEqual(inputs[i]["references"],["11",0])
                        self.assertEqual(inputs[3]["text"],["13",0])
                        self.assertEqual(inputs[4]["ref_latents"],["19",0])
                    continue
                attention = {"mixed_lora": "qk_int8", "refs_native8": "sage_triton",
                             "ref_quality_native8": "sage_triton"}.get(mode, "dense")
                self.assertEqual(inputs[1]["attention"], attention)
                self.assertEqual(inputs[1]["io_profile"], "windows_nvme" if mode.endswith("_native8") else "system")
                self.assertEqual(inputs[2]["model"], "MAGI-2-INT4-ConvRot")
                sample = inputs[4]
                size = (320, 192, 1.0) if mode == "batch" else (640, 352, 2.0)
                if mode in ("contact", "contact_lora", "contact_native8"):
                    size = (256, 144, 2.0)
                    self.assertEqual((sample["variants"], sample["seed"]), (12, 42))
                if mode in ("single_native8", "shots_native8","quality_native8","fast_native8","lines_native8","fidelity_native8") or mode.startswith("ordered_"):
                    size = (256, 144, 2.0)
                    self.assertEqual(sample["seed"],42)
                if mode == "shots_native8":
                    self.assertEqual(sample["shots"], ["26",0])
                    self.assertEqual(inputs[26]["previous"], ["24",0])
                    self.assertEqual(inputs[24]["previous"], ["22",0])
                    self.assertEqual(len({inputs[i]["prompt"] for i in (3,23,25)}), 3)
                if mode in ("lines_native8","ordered_lines_native8","ordered_four_native8","ordered_aligned_four_native8","ordered_cached_four_native8"):
                    self.assertEqual(api["3"]["class_type"], "T8MAGI2PromptList")
                    self.assertEqual(sample["shots"], ["3",0])
                    self.assertEqual(len(set(inputs[3]["prompts"].splitlines())), 4 if "four" in mode else 8)
                    if mode=="ordered_cached_four_native8":
                        self.assertEqual(inputs[3]["prompt_cache"],["54",0])
                        self.assertEqual(inputs[54],dict(capacity_mib=64,revision=0))
                    else:self.assertNotIn("prompt_cache",inputs[3])
                self.assertEqual((sample["width"], sample["height"], sample["seconds"]), size)
                lora = mode in ("lora", "comfy_lora", "mixed_lora", "contact_lora")
                steps = 8 if mode.endswith("_native8") else 6 if lora else 16
                tuned = mode in ("quality_native8","ref_quality_native8","fast_native8","fidelity_native8")
                method = ("time_fast" if mode=="fast_native8" else "time_fidelity" if mode=="fidelity_native8"
                          else "time_quality" if tuned else "full")
                if mode.startswith("ordered_"):
                    expected={
                        "ordered_native8":("full","full","hot_rows"),
                        "ordered_lines_native8":("full","full","hot_rows"),
                        "ordered_quality_native8":("time_quality","full","hot_rows"),
                        "ordered_medium_native8":("time_fast","routing_medium","hot_rows"),
                        "ordered_ring_native8":("time_fast","routing_high","rotating_rows"),
                        "ordered_four_native8":("full","full","rotating_rows"),
                        "ordered_cached_four_native8":("full","full","rotating_rows"),
                        "ordered_aligned_four_native8":("full","full","rotating_rows"),
                        "ordered_fast_native8":("time_fast","routing_high","standard")}
                    method,policy,ram=expected[mode]
                    self.assertEqual(inputs[2]["swap"],["27",0])
                    self.assertEqual(inputs[27],dict(swap=["1",0],io_window="wide256",
                                     expert_policy=policy,projection_policy="per_clip",ram_policy=ram))
                self.assertEqual((sample["steps"], sample["fps"], sample["acceleration"]),
                                 (steps, 12.5, method))
                if tuned:
                    self.assertEqual(inputs[2]["swap"],["27",0])
                    self.assertEqual(inputs[27]["swap"],["1",0])
                    self.assertEqual(inputs[27]["expert_policy"],"routing_medium" if mode=="fast_native8" else "full")
                if lora:
                    self.assertEqual(inputs[22]["model"], ["2", 0])
                    self.assertEqual(sample["model"], ["23" if mode == "comfy_lora" else "22", 0])
                    self.assertEqual(inputs[24]["source"], [sample["model"][0], 1])
                    if mode == "comfy_lora":
                        self.assertEqual(api["22"]["class_type"], "LoraLoaderModelOnly")
                        self.assertEqual(inputs[23]["model"], ["22", 0])
                        self.assertTrue(inputs[22]["lora_name"].endswith("_comfy.safetensors"))
                    else:
                        self.assertEqual(api["22"]["class_type"], "T8MAGI2LoRA")
                        self.assertEqual(inputs[22]["lora_name"], "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors")
                        self.assertEqual(inputs[22]["strength"], 1.0)
                        self.assertIs(inputs[22]["strict"], True)
                self.assertEqual(inputs[5]["samples"], ["4", 0])
                self.assertEqual(inputs[20]["source"], ["4", 1])
                self.assertEqual([inputs[6][k] for k in ("images", "audio", "fps")], [["5", n] for n in range(3)])
                self.assertEqual(inputs[7]["video"], ["6", 0])
                self.assertEqual(inputs[7]["format"], "mp4")
                self.assertEqual("variants" in sample, mode in ("batch", "contact", "contact_lora", "contact_native8"))
                self.assertEqual("first_frame" in sample, mode in ("frame", "both"))
                self.assertEqual("ref_latents" in sample,
                                 mode in ("refs", "mixed", "both", "comfy_lora", "mixed_lora", "refs_native8","ref_quality_native8"))
                if "first_frame" in sample:
                    self.assertEqual(sample["first_frame"], ["18", 0])
                    self.assertEqual((inputs[18]["width"], inputs[18]["height"]), size[:2])
                if "ref_latents" in sample:
                    self.assertEqual(sample["ref_latents"], ["19", 0])
                    self.assertEqual(inputs[3]["prompt"], ["13", 0])
                    for uid in (3, 13, 14, 19):
                        self.assertEqual(inputs[uid]["references"], ["11", 0])

    def test_lora_baselines(self):
        examples = {mode: api for mode, _, api in pairs()}
        for mode, baseline in (("lora", "text"), ("comfy_lora", "refs"),
                               ("mixed_lora", "mixed"), ("contact_lora", "contact")):
            with self.subTest(mode=mode):
                api, base = examples[mode], examples[baseline]
                for uid in ("3", "8", "9", "10", "11", "13", "14", "15", "16", "19"):
                    self.assertEqual(api.get(uid), base.get(uid))
                self.assertEqual(api["4"]["class_type"], base["4"]["class_type"])
                expected = {**base["4"]["inputs"], "model": api["4"]["inputs"]["model"], "steps": 6}
                self.assertEqual(api["4"]["inputs"], expected)

    def test_native_eight_step_baselines(self):
        examples = {mode: api for mode, _, api in pairs()}
        prefixes = [api["7"]["inputs"]["filename_prefix"] for api in examples.values() if "7" in api]
        self.assertEqual(len(prefixes), len(set(prefixes)))
        for mode, baseline, attention in (("refs_native8", "refs", "sage_triton"),
                                          ("contact_native8", "contact", "dense")):
            with self.subTest(mode=mode):
                api, base = examples[mode], examples[baseline]
                self.assertEqual(set(api), set(base))
                self.assertEqual(api["4"]["inputs"]["model"], ["2", 0])
                self.assertEqual(api["2"]["class_type"], "T8MAGI2ModelLoader")
                changes = {"1": {"attention": attention, "io_profile": "windows_nvme"}, "4": {"steps": 8},
                           "7": {"filename_prefix": f"video/MAGI2-T8/{mode}"}}
                for uid, node in base.items():
                    self.assertEqual(api[uid]["class_type"], node["class_type"])
                    self.assertEqual(api[uid]["inputs"], {**node["inputs"], **changes.get(uid, {})})

    def test_execute_multireference_branches_on_cpu(self):
        import torch

        image = torch.zeros((1, 24, 32, 3), device="cpu")
        audio = {"waveform": torch.zeros((1, 1, 16000), device="cpu"), "sample_rate": 8000}
        video = SimpleNamespace(get_components=lambda: SimpleNamespace(
            images=image.expand(25, -1, -1, -1), frame_rate=12.5, audio=audio))
        for mode, _, api in pairs():
            if mode not in ("check", "refs", "mixed", "both", "comfy_lora", "mixed_lora", "refs_native8"):
                continue
            with self.subTest(mode=mode):
                mixed = mode in ("mixed", "mixed_lora")
                results = {"8": (image,), "9": (video if mixed else image,), "10": (audio,)}
                for uid in ("11", "13", "14"):
                    op = api[uid]
                    cls = package.NODE_CLASS_MAPPINGS[op["class_type"]]
                    kwargs = {k: results[v[0]][v[1]] if isinstance(v, list) else v for k, v in op["inputs"].items()}
                    results[uid] = getattr(cls(), cls.FUNCTION)(**kwargs)
                count = 3 if mixed else 2
                self.assertEqual(len(results["11"][0]), count)
                self.assertNotIn("@", results["13"][0])
                for i in range(1, count + 1):
                    self.assertIn(f"ref_{i}", results["13"][0])
                self.assertEqual(results["14"][0].device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
