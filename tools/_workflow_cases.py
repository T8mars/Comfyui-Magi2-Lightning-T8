"""In-memory node regression cases and reusable graph builder. No workflow files are installed."""
from __future__ import annotations

import uuid


ACTION_SEED = 34761
SEEDED_SHOTS=(
    "清晨，一只黄绿色的小鸟从树枝上振翅飞走。镜头轻微跟拍，能听见两声清亮的鸟鸣和沙沙的树叶声。",
    "海边的礁石，浪花迎面打来，白色水珠在阳光下飞溅。低角度固定镜头，能听到海浪拍打礁石的声音。",
    "固定镜头，近景，一位穿深色西装的成年大提琴手在舞台上拉琴，琴弓来回运动，能听见低沉而悠扬的大提琴声。",
)
ACTION_PROMPTS={
    'staff':'固定全身远景，武馆里一名穿红色练功服的成年武术运动员双手持一根长木棍，迅速转身横扫，紧接着上步把棍尾重重顿在木地板上，稳稳站定。日光从右边照入，听见棍子划过空气的呼呼声和最后一声清脆的撞击。一个连续镜头。',
    'pads':'侧面中景，拳击馆里一位戴蓝色拳套的成年拳手向穿黑衣的成年教练举起的两只红色手靶迅速打出左右两记直拳，手靶随击打后退，拳手收回双手护住下颌。镜头固定，能听到两下短促的击靶声。一个连续镜头。',
    'vault':'侧面全景，晴天室外运动场，一名穿蓝色上衣的成年跑酷运动员从左向右加速跑来，双手撑住齐腰高的矮墙，快速侧身腾空翻越，双脚落地接着向右跑。镜头平稳跟拍，能听见鞋底擦地和落地的声音。',
}
TEXT_PROMPT = "雨夜的旧车站，黄铜怀表的秒针向前跳动。镜头缓慢推近，玻璃上掠过列车灯光。滴答声清晰，远处传来一声汽笛。"
REFS_PROMPT = "晨光中的机库，@图1中的飞行员伸出戴着皮手套的手。@图2中的狐狸凑近轻嗅。近景，固定镜头，能听见轻柔的呼吸声。"
HANGAR_PROMPT = ("一架停在雪地跑道上的红色双翼飞机。镜头从机翼旁低角度缓慢上升，跟随@图2中狐狸的脚步。"
                 "狐狸踏上金属翼面，走到驾驶舱边。@图1中的飞行员俯身轻轻摸摸它的头，笑了一声。"
                 "晨光照亮两张脸，围巾随风晃动，能听见爪子踩在金属上的轻响和远处的风声。")
MIXED_PROMPT = "保留@图1中飞行员的面部特征与服装，跟随@视频1中的动作和镜头节奏，环境音参考@音频1，背景是傍晚的机场。"
CONTACT_PROMPT = "雨滴落在蓝色瓷碗中，发出清脆的滴水声。"
NEXT_SHOTS = (
    "清晨，一只黄绿色的小鸟从树枝上振翅飞走。镜头轻微跟拍，能听见两声清亮的鸟鸣和沙沙的树叶声。",
    "海边的礁石，浪花迎面打来，白色水珠在阳光下飞溅。低角度固定镜头，能听到海浪拍打礁石的声音。",
    "中近景，一位成年中国女主持人微笑着看向镜头，用清晰的普通话说：“早上好！”窗外有树叶轻晃。",
)
DMD2 = "magi2_dmd2_v3_4-6step_WIP_g0042"
LORA_BASES = {"lora": ("text", 1), "comfy_lora": ("refs", 3),
              "mixed_lora": ("mixed", 4), "contact_lora": ("contact", 7)}
NATIVE8_BASES = {"refs_native8": ("refs", 3), "contact_native8": ("contact", 7),
                 "ref_quality_native8": ("refs",3)}
ORDERED = {
    "ordered_native8": ("full","full","hot_rows"),
    "ordered_quality_native8": ("time_quality","full","hot_rows"),
    "ordered_medium_native8": ("time_fast","routing_medium","hot_rows"),
    "ordered_fast_native8": ("time_fast","routing_high","standard"),
    "ordered_lines_native8": ("full","full","hot_rows"),
    "ordered_ring_native8": ("time_fast","routing_high","rotating_rows"),
    "ordered_four_native8": ("full","full","rotating_rows"),
    "ordered_cached_four_native8": ("full","full","rotating_rows"),
    "ordered_aligned_four_native8": ("full","full","rotating_rows"),
}
TIME_EXAMPLES = {
    **{k:v[:2] for k,v in ORDERED.items()},
    "fidelity_native8": ("time_fidelity","full"),
    "quality_native8": ("time_quality","full"),
    "ref_quality_native8": ("time_quality","full"),
    "fast_native8": ("time_fast","routing_medium"),
}
TEA_PROMPT = ('电影写实质感，春日午后，阳光穿过竹叶洒在一座安静的中式庭院里。'
          '连续镜头，中近景，一位三十岁左右的中国女子穿着浅青色亚麻衬衫，黑发挽在脑后。'
          '她坐在木桌旁，右手提起一只小巧的深棕色陶壶，往白瓷茶杯里缓缓倒茶，热气轻轻飘起。'
          '她抬眼看向镜头，微笑着用自然温柔的普通话说：“来，喝杯茶吧。”'
          '镜头平稳地缓慢推近，微风吹动几缕头发和背景的竹叶。'
          '声音是轻柔的流水声、清晰的说话声和远处的鸟鸣。画面干净，没有字幕，没有背景音乐。')

# Model, duration, maximum RAM and VRAM reserved for weights.
RAPID = {
    "fitq_light5": ("fitq", 5., 8, 0),
    "fitq_light10": ("fitq", 10., 8, 0),
    "fitq_480p5": ("fitq", 5., 16, -1),
    "fitq_480p10": ("fitq", 10., 16, -1),
    "int4_480p5": ("int4", 5., 16, -1),
    "int4_480p10": ("int4", 10., 16, -1),
}

EXAMPLES = (
    ("00_T8_多参预检_CPU", "check", "沿用@图1中飞行员的护目镜和围巾，@图2中的狐狸抬头看她。"),
    ("01_T8_文生视频", "text", TEXT_PROMPT),
    ("02_T8_首帧生视频", "frame", "从当前构图开始，飞行员的围巾在微风中轻轻飘动，她抬眼望向镜头。近处有衣料摩擦声，远处传来螺旋桨的低鸣。"),
    ("03_T8_双图多参", "refs", REFS_PROMPT),
    ("04_T8_图视频音混参", "mixed", MIXED_PROMPT),
    ("05_T8_首帧与双参", "both", "从首帧构图开始，@图1中的飞行员低头微笑，@图2中的狐狸从画面下缘探头看她。镜头轻轻后移，伴随短促的狐狸叫声。"),
    ("06_T8_批量种子", "batch", "高速微距镜头，雨滴落入蓝色瓷碗，水面漾开一圈波纹。晨光从左侧照入，传来清脆的滴水声。"),
    ("07_T8_十二种子选片", "contact", CONTACT_PROMPT),
    ("08_T8_下载进度_CPU", "progress", ""),
    ("09_T8_蒸馏LoRA文生视频", "lora", TEXT_PROMPT),
    ("10_T8_原生LoRA双图多参", "comfy_lora", REFS_PROMPT),
    ("11_T8_蒸馏LoRA图视频音混参", "mixed_lora", MIXED_PROMPT),
    ("12_T8_蒸馏LoRA十二种子", "contact_lora", CONTACT_PROMPT),
    ("13_T8_原生8步双图多参", "refs_native8", REFS_PROMPT),
    ("14_T8_原生8步十二种子", "contact_native8", CONTACT_PROMPT),
    ("15_T8_原生8步单条对照", "single_native8", CONTACT_PROMPT),
    ("16_T8_原生8步三组分镜", "shots_native8", CONTACT_PROMPT),
    ("17_T8_单条时间并行对照", "quality_native8", CONTACT_PROMPT),
    ("18_T8_双图多参时间并行", "ref_quality_native8", REFS_PROMPT),
    ("19_T8_单条专家筛选实验", "fast_native8", CONTACT_PROMPT),
    ("20_T8_原生8步八个独立分镜", "lines_native8", CONTACT_PROMPT),
    ("21_T8_保留前四步时间并行", "fidelity_native8", CONTACT_PROMPT),
    ("22_T8_固定投影原生8步", "ordered_native8", CONTACT_PROMPT),
    ("23_T8_固定投影全专家五轮", "ordered_quality_native8", CONTACT_PROMPT),
    ("24_T8_固定投影中等筛选四轮", "ordered_medium_native8", CONTACT_PROMPT),
    ("25_T8_固定投影较强筛选四轮", "ordered_fast_native8", CONTACT_PROMPT),
    ("26_T8_固定投影八个分镜", "ordered_lines_native8", CONTACT_PROMPT),
    ("27_T8_原生接口文生视频", "host_text_native8", CONTACT_PROMPT),
    ("28_T8_原生接口双图多参", "host_refs_native8", REFS_PROMPT),
    ("29_T8_轮换缓存四轮快速预览", "ordered_ring_native8", CONTACT_PROMPT),
    ("30_T8_完整8步四个独立分镜", "ordered_four_native8", CONTACT_PROMPT),
    ("31_T8_双图多参480p", "host_hangar_native8", HANGAR_PROMPT),
    ("32_T8_原生条件合并四个分镜", "host_shots_native8", CONTACT_PROMPT),
    ("33_T8_双图多参四个种子", "host_seeds_native8", REFS_PROMPT),
    ("34_T8_保真顺序单条对照", "host_aligned_native8", CONTACT_PROMPT),
    ("35_T8_保真顺序四个分镜", "ordered_aligned_four_native8", CONTACT_PROMPT),
    ("36_T8_四轮预测反馈预览", "host_feedback_native8", CONTACT_PROMPT),
    ("37_T8_双图与原始LoRA直连_默认旁路", "host_raw_native8", REFS_PROMPT),
    ("38_T8_双图多参_音频与文本保护", "host_av_native8", REFS_PROMPT),
    ("39_T8_原生高级采样_保真单条", "host_advanced_native8", CONTACT_PROMPT),
    ("40_T8_原生高级采样_双图与LoRA", "host_advanced_refs8", REFS_PROMPT),
    ("41_T8_双图10步_后段密集采样与音频校正", "host_paired_refs10", REFS_PROMPT),
    ("42_T8_原生KSampler_保真单条", "host_ks_native8", CONTACT_PROMPT),
    ("43_T8_原生KSampler_双图与LoRA", "host_ks_refs8", REFS_PROMPT),
    ("44_T8_FITQ_单条8步", "host_fitq_native8", CONTACT_PROMPT),
    ("45_T8_FITQ_双图8步", "host_fitq_refs8", REFS_PROMPT),
    ("46_T8_双图修改提示词_复用视觉特征", "host_vision_refs8", REFS_PROMPT),
    ("47_T8_高动态三镜_低分辨率16步", "host_action16", "\n".join(ACTION_PROMPTS.values())),
    ("48_T8_INT4与FITQ专家_单条8步", "host_hybrid_native8", CONTACT_PROMPT),
    ("49_T8_INT4与FITQ专家_双图8步", "host_hybrid_refs8", REFS_PROMPT),
    ("50_T8_分阶段放大_8步加2步保留原声", "host_refine10", CONTACT_PROMPT),
    ("51_T8_文戏和武戏_每镜独立步数", "host_steps_per_shot",
     "\n".join((NEXT_SHOTS[2], ACTION_PROMPTS["pads"], ACTION_PROMPTS["vault"]))),
    ("52_T8_同种子对照_8和16和25步", "host_steps_compare", "\n".join(ACTION_PROMPTS.values())),
    ("53_T8_文戏和武戏_每镜独立分辨率与步数", "host_step_sizes",
     "\n".join((NEXT_SHOTS[2], ACTION_PROMPTS["pads"], ACTION_PROMPTS["vault"]))),
    ("54_T8_改一行分镜_复用Qwen提示词编码", "ordered_cached_four_native8", CONTACT_PROMPT),
    ("55_T8_双图多参_正交变换与音频保护", "host_hadamard_native8", REFS_PROMPT),
    ("56_T8_角色参考包_图片预编码与保存", "make_refmod", REFS_PROMPT),
    ("57_T8_加载角色参考包_双图与可选LoRA", "host_refmod_native8", REFS_PROMPT),
    ("58_T8_只重算改动的分镜_保留音视频结果", "host_step_reuse",
     "\n".join((NEXT_SHOTS[2], ACTION_PROMPTS["pads"], ACTION_PROMPTS["vault"]))),
    ("59_T8_文戏完整8步_动作分组16与25步", "host_step_groups",
     "\n".join((NEXT_SHOTS[2], ACTION_PROMPTS["pads"], ACTION_PROMPTS["vault"]))),
    ("60_T8_武戏同16步_完整与保真对照", "host_motion_pair", "\n".join(ACTION_PROMPTS.values())),
    ("61_T8_多参换素材_复用视觉特征和音画潜变量", "host_media_refs8", REFS_PROMPT),
    ("62_T8_分次看打靶_先保真再完整16步", "host_round_reuse", "\n".join(ACTION_PROMPTS.values())),
    ("63_T8_三镜自定种子_共读完整8步", "host_shot_seeds", "\n".join(SEEDED_SHOTS)),
    ("64_T8_FITQ_低显存_480P_5秒", "fitq_light5", TEA_PROMPT),
    ("65_T8_FITQ_低显存_480P_10秒", "fitq_light10", TEA_PROMPT),
    ("66_T8_FITQ_均衡_480P_5秒", "fitq_480p5", TEA_PROMPT),
    ("67_T8_FITQ_均衡_480P_10秒", "fitq_480p10", TEA_PROMPT),
    ("68_T8_INT4_均衡_480P_5秒", "int4_480p5", TEA_PROMPT),
    ("69_T8_INT4_均衡_480P_10秒", "int4_480p10", TEA_PROMPT),
)
PALETTE = {
    "source": ("#43698c", "#274059", "#192a3b"),
    "prompt": ("#39827c", "#23534f", "#173437"),
    "model": ("#7767a3", "#473967", "#2b2542"),
    "sample": ("#b77a3a", "#69451f", "#3b2b1d"),
    "output": ("#567f56", "#305137", "#203529"),
}
REF, LAT, FRAME = "MAGI2_REFERENCES", "MAGI2_REF_LATENTS", "MAGI2_FRAME"
MULTI = {"references": REF, **{f"image_{i}": "IMAGE" for i in range(1, 7)},
         "video_1": "VIDEO", "track_1": "AUDIO", "video_2": "VIDEO", "track_2": "AUDIO",
         "audio_1": "AUDIO", "audio_2": "AUDIO"}
SAMPLER = ({"model": "MAGI2_MODEL", "text": "MAGI2_TEXT"}, {"first_frame": FRAME, "ref_latents": LAT},
           {"samples": "MAGI2_SAMPLES", "report": "STRING"})
# Required inputs, optional inputs, outputs. Primitive widgets are added separately.
PORTS = {
    "LoadImage": ({}, {}, {"IMAGE": "IMAGE", "MASK": "MASK"}),
    "LoadVideo": ({}, {}, {"VIDEO": "VIDEO"}),
    "LoadAudio": ({}, {}, {"AUDIO": "AUDIO"}),
    "PreviewImage": ({"images": "IMAGE"}, {}, {}),
    "PreviewAny": ({"source": "*"}, {}, {"STRING": "STRING"}),
    "CreateVideo": ({"images": "IMAGE"}, {"audio": "AUDIO"}, {"VIDEO": "VIDEO"}),
    "SaveVideo": ({"video": "VIDEO"}, {}, {"video": "VIDEO"}),
    "MarkdownNote": ({}, {}, {}),
    "T8MAGI2BlockSwap": ({}, {}, {"swap": "MAGI2_SWAP"}),
    "T8MAGI2ExpertPolicy": ({"swap":"MAGI2_SWAP"}, {}, {"swap":"MAGI2_SWAP"}),
    "T8MAGI2FitqExperts": ({"swap":"MAGI2_SWAP"}, {}, {"swap":"MAGI2_SWAP"}),
    "T8MAGI2Status": ({}, {}, {"report": "STRING"}),
    "T8MAGI2ModelLoader": ({}, {"swap": "MAGI2_SWAP"}, {"model": "MAGI2_MODEL"}),
    "T8MAGI2LoRA": ({"model": "MAGI2_MODEL"}, {}, {"model": "MAGI2_MODEL", "report": "STRING"}),
    "T8MAGI2NativeLoRA": ({"model": "MODEL"}, {}, {"model": "MODEL", "report": "STRING"}),
    "T8MAGI2ComfyLoader": ({}, {"swap": "MAGI2_SWAP"}, {"model": "MODEL"}),
    "T8MAGI2NativeLoader": ({}, {"swap":"MAGI2_SWAP","references":REF,"vision_cache":"T8MAGI2_VISUAL_CACHE","prompt_cache":"T8MAGI2_PROMPT_CACHE"}, {"model":"MODEL","clip":"CLIP"}),
    "T8MAGI2VisualCache": ({},{},{"vision_cache":"T8MAGI2_VISUAL_CACHE"}),
    "T8MAGI2PromptCache": ({},{},{"prompt_cache":"T8MAGI2_PROMPT_CACHE"}),
    "CLIPTextEncode": ({"clip":"CLIP"}, {}, {"CONDITIONING":"CONDITIONING"}),
    "T8MAGI2JointGuide": ({"model":"MODEL","positive":"CONDITIONING"},SAMPLER[1],
                         {"guider":"GUIDER","latent_image":"LATENT"}),
    "T8MAGI2JointNoise": ({},{},{"NOISE":"NOISE"}),
    "T8MAGI2KSamplerPrepare": ({"model":"MODEL"},SAMPLER[1],
                 {"model":"MODEL","negative":"CONDITIONING","latent_image":"LATENT"}),
    "KSampler": ({"model":"MODEL","positive":"CONDITIONING","negative":"CONDITIONING",
                  "latent_image":"LATENT"},{},{"LATENT":"LATENT"}),
    "T8MAGI2PairedSchedule": ({"guider":"GUIDER","sigmas":"SIGMAS"},{},{"guider":"GUIDER","sigmas":"SIGMAS"}),
    "T8MAGI2JointResult": ({"model":"MODEL","latent":"LATENT"},{},SAMPLER[2]),
    "RandomNoise": ({},{},{"NOISE":"NOISE"}),
    "KSamplerSelect": ({},{},{"SAMPLER":"SAMPLER"}),
    "BasicScheduler": ({"model":"MODEL"},{},{"SIGMAS":"SIGMAS"}),
    "SamplerCustomAdvanced": ({"noise":"NOISE","guider":"GUIDER","sampler":"SAMPLER",
                               "sigmas":"SIGMAS","latent_image":"LATENT"},{},
                              {"output":"LATENT","denoised_output":"LATENT"}),
    "ConditioningCombine": ({"conditioning_1":"CONDITIONING","conditioning_2":"CONDITIONING"}, {},
                            {"CONDITIONING":"CONDITIONING"}),
    "T8MAGI2NativeShot": ({"positive":"CONDITIONING"}, {"previous":"T8MAGI2_SHOTS","ref_latents":LAT},
                          {"shots":"T8MAGI2_SHOTS"}),
    "T8MAGI2NativeShotSampler": ({"model":"MODEL","shots":"T8MAGI2_SHOTS"},{"first_frame":FRAME},SAMPLER[2]),
    "T8MAGI2MixedStepSampler": ({"model":"MODEL","shots":"T8MAGI2_SHOTS"},{"first_frame":FRAME},SAMPLER[2]),
    "T8MAGI2NativeSampler": ({"model":"MODEL","positive":"CONDITIONING"},SAMPLER[1],SAMPLER[2]),
    "T8MAGI2NativeBatchSampler": ({"model":"MODEL","positive":"CONDITIONING"},SAMPLER[1],SAMPLER[2]),
    "T8MAGI2NativeVAELoader": ({"samples":"MAGI2_SAMPLES"}, {},
                    {"video_latent":"LATENT","video_vae":"VAE","audio_latent":"LATENT","audio_vae":"VAE","fps":"FLOAT"}),
    "VAEDecode": ({"samples":"LATENT","vae":"VAE"}, {}, {"IMAGE":"IMAGE"}),
    "VAEDecodeAudio": ({"samples":"LATENT","vae":"VAE"}, {}, {"AUDIO":"AUDIO"}),
    "LoraLoaderModelOnly": ({"model": "MODEL"}, {}, {"MODEL": "MODEL"}),
    "T8MAGI2FromModel": ({"model": "MODEL"}, {}, {"model": "MAGI2_MODEL", "report": "STRING"}),
    "T8MAGI2TextEncode": ({}, {"references": REF,"vision_cache":"T8MAGI2_VISUAL_CACHE","prompt_cache":"T8MAGI2_PROMPT_CACHE"}, {"text": "MAGI2_TEXT"}),
    "T8MAGI2ShotSeeds": ({"shots": "T8MAGI2_SHOTS"}, {}, {"shots": "T8MAGI2_SHOTS"}),
    "T8MAGI2PromptList": ({}, {"references": REF, "ref_latents": LAT,"vision_cache":"T8MAGI2_VISUAL_CACHE","prompt_cache":"T8MAGI2_PROMPT_CACHE"}, {"shots": "T8MAGI2_SHOTS"}),
    "T8MAGI2EncodeFrame": ({"image": "IMAGE"}, {}, {"first_frame": FRAME}),
    "T8MAGI2Refine": ({"samples":"MAGI2_SAMPLES","images":"IMAGE","target":"LATENT","sigmas":"SIGMAS"},
                       {},{"latent_image":"LATENT","sigmas":"SIGMAS"}),
    "T8MAGI2MultiReference": ({}, MULTI, {"references": REF, "report": "STRING"}),
    "T8MAGI2ReferenceInputs": ({},{f"{part}_{i}":part.upper()
                  for part,n in (("image",10),("video",5),("audio",5)) for i in range(1,n+1)},
                  {"references":REF,"prompt":"STRING","report":"STRING"}),
    "T8MAGI2ReferencePrompt": ({"references": REF}, {}, {"prompt": "STRING", "report": "STRING"}),
    "T8MAGI2ReferencePreview": ({"references": REF}, {}, {"preview": "IMAGE", "report": "STRING"}),
    "T8MAGI2EncodeReferences": ({"references": REF}, {"vision_cache":"T8MAGI2_VISUAL_CACHE"}, {"ref_latents": LAT}),
    "T8MAGI2ExportRefMod": ({"references": REF, "ref_latents": LAT}, {}, {"report":"STRING"}),
    "T8MAGI2RefModLoader": ({},{"references":REF,"ref_latents":LAT},
                            {"references":REF,"ref_latents":LAT,"slots":"STRING"}),
    "T8MAGI2Sampler": SAMPLER,
    "T8MAGI2BatchSampler": SAMPLER,
    "T8MAGI2Shot": ({"text": "MAGI2_TEXT"}, {"previous": "T8MAGI2_SHOTS", "ref_latents": LAT},
                     {"shots": "T8MAGI2_SHOTS"}),
    "T8MAGI2ShotSampler": ({"model": "MAGI2_MODEL", "shots": "T8MAGI2_SHOTS"},
                            {"first_frame": FRAME}, SAMPLER[2]),
    "T8MAGI2Decode": ({"samples": "MAGI2_SAMPLES"}, {}, {"images": "IMAGE", "audio": "AUDIO", "fps": "FLOAT"}),
}


class Graph:
    def __init__(self):
        self.nodes, self.api, self.links, self.groups = {}, {}, [], []

    def group(self, title, x, width, height, color):
        self.groups.append({"id": len(self.groups) + 1, "title": title, "bounding": [x, 0, width, height],
                            "color": PALETTE[color][0], "font_size": 23, "flags": {}})

    def add(self, uid, kind, title, rect, color, wires=None, **widgets):
        required, optional, outputs = PORTS[kind]
        wires = wires or {}
        sockets = {**required, **optional}
        for field in wires:
            if field not in sockets:
                sockets[field] = {"prompt": "STRING", "text":"STRING", "fps": "FLOAT"}[field]
        props = {"Node name for S&R": kind}
        if not kind.startswith("T8"):
            props["cnr_id"] = "comfy-core"
        node = {
            "id": uid, "type": kind, "title": title, "pos": list(rect[:2]), "size": list(rect[2:]),
            "flags": {}, "order": len(self.nodes), "mode": 0, "inputs": [],
            "outputs": [{"name": key, "type": dtype, "slot_index": i, "links": None}
                        for i, (key, dtype) in enumerate(outputs.items())],
            "properties": {} if kind == "MarkdownNote" else props, "widgets_values": list(widgets.values()),
            "widgets_values_named": widgets, "color": PALETTE[color][1], "bgcolor": PALETTE[color][2],
        }
        self.nodes[uid] = node
        if kind == "MarkdownNote":
            return
        values = {k: v for k, v in widgets.items() if k not in ("upload", "control_after_generate")}
        for index, (key, dtype) in enumerate(sockets.items()):
            port = {"name": key, "type": dtype, "link": None}
            if key in optional:
                port["shape"] = 7
            if key in widgets:
                port["widget"] = {"name": key}
            node["inputs"].append(port)
            if key in wires:
                origin, slot = wires[key]
                out = self.nodes[origin]["outputs"][slot]
                link = port["link"] = len(self.links) + 1
                out["links"] = (out["links"] or []) + [link]
                self.links.append([link, origin, slot, uid, index, out["type"]])
                values[key] = [str(origin), slot]
        self.api[str(uid)] = {"class_type": kind, "inputs": values, "_meta": {"title": title}}

    def canvas(self, name):
        width = max(x["bounding"][0] + x["bounding"][2] for x in self.groups)
        return {
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, "T8/MAGI2/" + name)), "revision": 0,
            "last_node_id": max(self.nodes), "last_link_id": len(self.links), "nodes": list(self.nodes.values()),
            "links": self.links, "groups": self.groups, "config": {}, "version": 0.4,
            "extra": {"ds": {"scale": min(0.74, round(1260 / width, 2)), "offset": [75, 95]}},
        }


def references(g, mode, prompt):
    check, mixed = mode == "check", mode == "mixed"
    g.group("01   素材与顺序", 0, 730, 1140, "source")
    g.group("02   提示词与预览", 760, 450, 1140, "prompt")
    g.add(8, "LoadImage", "图 1  ·  飞行员", (25, 100, 310, 310), "source", image="aviator.jpg", upload="image")
    media = {"image_1": (8, 0)}
    if mixed:
        g.add(9, "LoadVideo", "视频 1  ·  替换为动作短片", (25, 485, 310, 310), "source", file="motion.mp4")
        g.add(10, "LoadAudio", "音频 1  ·  替换为环境音", (25, 875, 310, 190), "source", audio="sound.wav")
        media.update(video_1=(9, 0), audio_1=(10, 0))
        note = ("替换图片、动作视频和声音文件。建议先用 **2 秒** 片段，单条视频或独立音频可用 2–30 秒。\n\n"
                "模板关闭视频原声，音频单独编号。若需替换视频原声，将音频改接 track_1，移除顺序里的 a1 和提示中的 @音频1。")
    else:
        g.add(9, "LoadImage", "图 2  ·  狐狸", (25, 490, 310, 310), "source", image="fox.jpg", upload="image")
        media["image_2"] = (9, 0)
        note = ("请在左侧上传两张单图。每张图占一个编号，图片批次会逐张展开。\n\n"
                "默认按图、视频、独立音频排序。可填 `i2,i1` 交换两张图，提示中的 @图1 随之指向排在最前的图。")
        if mode == "both":
            note += "\n\n首帧复用图 1。可为首帧编码单独接图，宽高应与采样一致。"
        if check:
            note += "\n\n此画布只检查素材和提示词，不加载权重。"
    g.add(11, "T8MAGI2MultiReference", "多参编排  ·  从上到下编号", (380, 100, 325, 430), "source",
          media, order="i1,v1,a1" if mixed else "", include_video_audio=not mixed)
    g.add(12, "MarkdownNote", "如何更换参考素材", (380, 610, 325, 285), "source", text=note)
    g.add(13, "T8MAGI2ReferencePrompt", "编辑提示词  ·  检查参考编号", (785, 100, 400, 260), "prompt",
          {"references": (11, 0)}, prompt=prompt, strict=True)
    g.add(14, "T8MAGI2ReferencePreview", "生成参考缩略图", (785, 445, 400, 90), "prompt", {"references": (11, 0)})
    if check:
        g.group("03   核对编号与画面", 1240, 470, 1140, "output")
        g.add(15, "PreviewImage", "参考画面与波形", (1265, 560, 420, 400), "output", {"images": (14, 0)})
        g.add(16, "PreviewAny", "已转换为全局编号的提示词", (1265, 100, 420, 200), "output", {"source": (13, 0)})
        g.add(17, "PreviewAny", "检查编号与未点名的素材", (1265, 380, 420, 115), "output", {"source": (13, 1)})
    else:
        g.add(15, "PreviewImage", "核对参考画面与波形", (785, 615, 400, 240), "prompt", {"images": (14, 0)})
        g.add(16, "PreviewAny", "参考编号与时长", (785, 930, 400, 155), "prompt", {"source": (13, 1)})


def lora_chain(g, x, comfy):
    if comfy:
        g.add(22, "LoraLoaderModelOnly", "ComfyUI 原生 LoRA  ·  仅模型", (x, 100, 460, 150), "model",
              {"model": (2, 0)}, lora_name=DMD2 + "_comfy.safetensors", strength_model=1.0)
        g.add(23, "T8MAGI2FromModel", "转回 MAGI-2 采样模型", (x, 325, 460, 105), "model",
              {"model": (22, 0)})
        output = 23
        note = ("请选择经过转换的 `_comfy.safetensors` 文件。直接改文件名无法转换权重。\n\n"
                "原生 LoRA 节点连接在两个 T8 节点之间。先检查下方报告，确认权重已匹配，再比较双图细节。")
    else:
        g.add(22, "T8MAGI2LoRA", "T8 蒸馏 LoRA  ·  严格检查", (x, 100, 460, 200), "model",
              {"model": (2, 0)}, lora_name=DMD2 + ".safetensors", strength=1.0, strict=True)
        output = 22
        note = ("请选择社区发布的原始 `g0042.safetensors` 权重。默认强度为 **1.0**，建议保留严格检查。\n\n"
                "在下方报告中核对权重匹配情况。要使用 ComfyUI 原生 LoRA 节点，请打开工作流 10。")
    g.add(25, "MarkdownNote", "DMD2 v3 实验版  ·  models/loras", (x, 505, 460, 200), "model", text=note)
    g.add(24, "PreviewAny", "查看 LoRA 加载报告", (x, 780, 460, 310), "model", {"source": (output, 1)})
    return output, 0


def refine_tail(g, name, mode, w):
    s,o = w+450,w+900
    g.group("05   尾段细化",s-25,420,1140,"sample")
    g.group("06   保留原声",o-25,420,1140,"output")
    g.add(30,"T8MAGI2JointGuide","目标尺寸 · 512 × 288",(w,100,370,252),"prompt",
          {"model":(2,0),"positive":(3,0)},width=512,height=288,seconds=2.,fps=12.5)
    g.add(43,"BasicScheduler","完整时间表 · 从中截取最后两步",(w,423,370,188),"prompt",
          {"model":(2,0)},scheduler="normal",steps=8,denoise=1.)
    g.add(50,"T8MAGI2Refine","放大后用 Wan 2.2 重新编码",(w,684,370,225),"prompt",
          {"samples":(4,0),"images":(28,0),"target":(30,1),"sigmas":(43,0)},
          vae="Wan2.2_VAE.pth",tail_steps=2)
    g.add(42,"T8MAGI2JointNoise","细化的独立噪声",(s,100,370,108),"sample",
          seed=9223,control_after_generate="fixed")
    g.add(44,"KSamplerSelect","原生采样器选择 · Euler",(s,272,370,91),"sample",sampler_name="euler")
    g.add(45,"SamplerCustomAdvanced","只执行截取的尾段",(s,427,370,170),"sample",
          {"noise":(42,0),"guider":(30,0),"sampler":(44,0),"sigmas":(50,1),"latent_image":(50,0)})
    g.add(46,"T8MAGI2JointResult","读取细化后的画面",(s,662,370,120),"sample",
          {"model":(2,0),"latent":(45,0)})
    g.add(51,"PreviewAny","第二阶段计时",(s,858,370,212),"sample",{"source":(46,1)})
    g.add(52,"T8MAGI2NativeVAELoader","加载细化后的画面解码器",(o,100,370,207),"output",{"samples":(46,0)},
          video_decoder="turbo_vae",audio_decoder="ear_vae.pyt",tile_size=256)
    g.add(53,"VAEDecode","原生 VAE 解码 · 放大后",(o,375,370,88),"output",{"samples":(52,0),"vae":(52,1)})
    g.add(6,"CreateVideo","细化画面与第一阶段原声",(o,524,370,221),"output",
          {"images":(53,0),"audio":(29,0),"fps":(52,4)},fps=12.5,bit_depth="auto",
          color_space="sRGB",chroma_subsampling="auto",codec="none")
    g.add(7,"SaveVideo","保存 MP4",(o,807,370,284),"output",
          {"video":(6,0)},filename_prefix=f"video/MAGI2-T8/{mode}",format="mp4",
          **{"format.codec":"auto","codec":"auto"})
    g.add(21,"MarkdownNote","比较预览和细化结果",(w-450,735,370,340),"prompt",
          text="第一阶段按 256×144 跑满 8 步，第二阶段在 512×288 补两步。实验路径，补步会改变细节或动作，短片可能更慢。\n\n"
               "只改第二阶段的设置时可使用 ComfyUI 缓存。保持两阶段时长和宽高比一致。可以在第一阶段视频解码和重编码之间接放大节点。\n\n"
               "输出保留第一阶段原声。如需第二阶段的声音，把原生音频解码器的两个输入改接最后一列的双 VAE。")
    return g.canvas(name), g.api


def native_graph(name,mode,prompt):
    g = Graph()
    rapid = RAPID.get(mode)
    hangar = mode=="host_hangar_native8"
    paired = mode=="host_paired_refs10"
    standard = mode in ("host_ks_native8","host_ks_refs8")
    advanced = mode in ("host_advanced_native8","host_advanced_refs8") or paired
    sized = mode=="host_step_sizes"
    step_reuse = mode=="host_round_reuse"
    reuse = mode=="host_step_reuse" or step_reuse
    grouped = mode=="host_step_groups"
    motion_pair = mode=="host_motion_pair" or step_reuse
    compare = mode=="host_steps_compare" or motion_pair
    mixed = sized or reuse or grouped or compare or mode=="host_steps_per_shot"
    assigned = mode=="host_shot_seeds"
    action = mode=="host_action16" or mixed or assigned
    refine = mode=="host_refine10"
    aligned = mode in ("host_aligned_native8","host_advanced_native8","host_ks_native8") or action or refine
    feedback = mode=="host_feedback_native8"
    scenes = mode=="host_shots_native8"
    seeds = mode=="host_seeds_native8"
    refmod = mode=="host_refmod_native8"
    raw = mode in ("host_raw_native8","host_advanced_refs8","host_ks_refs8") or refmod
    hadamard = mode=="host_hadamard_native8"
    av = mode=="host_av_native8" or paired or hadamard
    fitq = rapid[0]=="fitq" if rapid else mode in ("host_fitq_native8","host_fitq_refs8")
    hybrid = mode in ("host_hybrid_native8","host_hybrid_refs8")
    media_cache = mode=="host_media_refs8"
    vision = mode=="host_vision_refs8" or media_cache
    multi = mode in ("host_refs_native8","host_fitq_refs8","host_hybrid_refs8") or hangar or seeds or raw or av or vision
    if refmod:
        g.group("01   复用角色包",0,550,1140,"source")
        g.group("02   提示词与预览",580,630,1140,"prompt")
        g.add(11,"T8MAGI2RefModLoader","选择 56 保存的角色包",(25,100,500,220),"source",
              refmod="T8_aviator_fox.safetensors",picks="",position="append")
        g.add(17,"PreviewAny","核对包内图号和实际编号",(25,405,500,245),"output",{"source":(11,2)})
        g.add(12,"MarkdownNote","先用 56 保存，刷新后再选包",(25,735,500,320),"source",
              text="默认读取 56 保存的双图包。留空使用全部，填 2,1 将狐狸放在飞行员之前，请同步修改提示词。\n\n"
                   "如需混入视频或音轨，请把同一组已有素材和编码一起接到左上角的两个接口。append 追加在后，prepend 插入最前。\n\n"
                   "LoRA 默认旁路。只换提示词时，图片与潜变量会随角色包一起复用。")
        g.add(13,"T8MAGI2ReferencePrompt","编辑提示词",(605,100,580,215),"prompt",
              {"references":(11,0)},prompt=prompt,strict=True)
        g.add(14,"T8MAGI2ReferencePreview","参考素材预览",(605,400,580,85),"prompt",{"references":(11,0)})
        g.add(15,"PreviewImage","核对图片顺序",(605,570,580,270),"prompt",{"images":(14,0)})
        g.add(16,"PreviewAny","参考编号与时长",(605,925,580,155),"prompt",{"source":(13,1)})
    elif multi:
        references(g,"refs",prompt)
    base = 1240 if multi else 0
    middle = ([("独立文本条件","prompt"),("分镜顺序","prompt"),("联合采样","sample")]
              if scenes else [("原生文本与采样","sample")])
    if advanced:
        middle = [("联合音视频条件","prompt"),("原生高级采样","sample")]
    if action:
        middle = [("分镜与种子" if assigned else "三条独立分镜" if mixed else "三条独立动作","prompt"),
                  ("同种子算法对照" if motion_pair else "同种子步数对照" if compare else "每镜独立步数" if mixed else "联合采样","sample")]
    if standard:
        middle = [("联合音视频条件","prompt"),("原生 KSampler","sample")]
    if raw:
        middle.insert(0,("可选模型 LoRA","model"))
    for i,(title,color) in enumerate([("分片与内存","model"),*middle,
                                     ("原生双路解码","output"),("目标尺寸与重编码" if refine else "保存与核对","prompt" if refine else "output")]):
        g.group(f"{i+(3 if multi else 1):02}   {title}",base+450*i,420,1380 if hybrid else 1140,color)
    x=base+25
    y=x+450*len(middle)
    z,w=y+450,y+900
    g.add(1,"T8MAGI2BlockSwap","内存与预取",(x,100,370,292),"model",
          experts_per_batch=0,token_chunk=0,prefetch=True,fast_grouped_mm=True,
          ram_cache_gb=rapid[2] if rapid else 20 if assigned else -1,vram_cache_gb=rapid[3] if rapid else -1,
          int4_kernel="aligned" if aligned else "auto",
          attention="sage_fine" if rapid else "sage_av_hadamard" if hadamard else "sage_av" if av else "sage_fine" if multi else "dense",
          io_profile="windows_nvme")
    g.add(27,"T8MAGI2ExpertPolicy","专家筛选 · 近似预览" if feedback else "完整路由 · 固定投影",(x,455,370,170),"model",{"swap":(1,0)},
          expert_policy="routing_high" if feedback else "full",io_window="wide256",
          ram_policy="fitq_stream" if rapid and rapid[3]==0 else "rotating_rows" if scenes or seeds or feedback or action else "hot_rows",
          projection_policy="per_clip")
    loader = {"swap":(27,0)}
    if hybrid:
        g.add(48,"T8MAGI2FitqExperts","使用 FITQ 路由专家",(x,687,370,190),"model",loader,
              expert_model="MAGI-2-FITQ/2.25bpw",int4_opening=0,int4_layers="",int4_priority="off")
        loader={"swap":(48,0)}
    text = {"clip":(2,1)}
    joint = {"model":(2,0),"positive":(3,0)}
    if vision:
        g.add(30,"T8MAGI2VisualCache","复用已编码的参考素材",(25,905,310,142),"model",
              capacity_mib=128,revision=0)
        loader["vision_cache"]=(30,0)
    if multi:
        loader["references"] = (11,0)
        text["text"] = (13,0)
        joint["ref_latents"] = (11,1) if refmod else (19,0)
        if not refmod:
            reference_inputs={"references":(11,0)}
            if media_cache:
                reference_inputs["vision_cache"]=(30,0)
            g.add(19,"T8MAGI2EncodeReferences","保持两张参考图的顺序",(x,1179 if hybrid else 942,370,166),"model",
                  reference_inputs,vae="Wan2.2_VAE.pth",audio_decoder="ear_vae.pyt",image_budget="original")
    if action:
        g.add(2,"T8MAGI2ComfyLoader","加载 INT4 · 输出 MODEL",(x,690,370,141),"model",loader,
              model="MAGI-2-INT4-ConvRot",keep_cache=False)
    else:
        g.add(2,"T8MAGI2NativeLoader","加载 FITQ 与 Qwen3.5" if fitq else "加载 INT4 与 Qwen3.5",
              (x,939 if hybrid else 690,370,191 if vision else 181),"model",loader,
              model="MAGI-2-FITQ/2.25bpw" if fitq else "MAGI-2-INT4-ConvRot",text_encoder="auto",keep_cache=False)
    if raw:
        p=x+450
        g.add(22,"T8MAGI2NativeLoRA","原始 LoRA · 默认不加载",(p,100,370,207),"model",
              {"model":(2,0)},lora_name="（未选择）",strength=0.,strict=True)
        g.add(23,"PreviewAny","查看 LoRA 匹配层与强度",(p,390,370,365),"model",{"source":(22,1)})
        g.add(24,"MarkdownNote","叠加多个 LoRA",(p,840,370,248),"prompt",
              text="强度为 0 时，采样器不加载 LoRA。\n\n"
                   "要启用时，选取 MAGI-2 适配器并设置强度。这个节点可读取原始权重，多个节点按顺序相连。"
                   "若再接原生「仅模型加载 LoRA」，给原生节点选择转换后的文件。请勿重复叠加同一份权重。")
        joint["model"]=(22,0)
    if standard:
        p=y-450
        setup={k:v for k,v in joint.items() if k!="positive"}
        g.add(3,"CLIPTextEncode","原生正面提示 · Qwen3.5",(p,100,370,222),"prompt",text,text="" if multi else prompt)
        g.add(4,"T8MAGI2KSamplerPrepare","准备音视频与空负面条件",(p,390,370,273),"prompt",setup,
              width=640 if multi else 256,height=352 if multi else 144,seconds=2.,fps=12.5,noise_mode="magi2")
        g.add(42,"MarkdownNote","噪声与种子",(p,741,370,274),"prompt",
              text="magi2 从 KSampler 种子生成独立的画面和声音噪声，沿用原项目的规则。\n\n"
                   "comfy 使用 KSampler 提供的噪声。同一个数字会产生不同的初始状态。\n\n"
                   "模型没有负面提示词，请保留准备节点的空负面条件。")
        g.add(45,"KSampler","原生采样 · CFG 1 · Euler",(y,100,370,382),"sample",
              {"model":(4,0),"positive":(3,0),"negative":(4,1),"latent_image":(4,2)},
              seed=23803 if multi else 42,control_after_generate="fixed",steps=8,cfg=1.,
              sampler_name="euler",scheduler="normal",denoise=1.)
        g.add(46,"T8MAGI2JointResult","读取联合音视频与计时",(y,572,370,166),"sample",
              {"model":(4,0),"latent":(45,0)})
    elif advanced:
        p=y-450
        g.add(3,"CLIPTextEncode","原生文本编码 · Qwen3.5",(p,100,370,185),"prompt",text,text="" if multi else prompt)
        g.add(4,"T8MAGI2JointGuide","准备音视频与条件",(p,352,370,252),"prompt",joint,
              width=640 if multi else 256,height=352 if multi else 144,seconds=2.,fps=12.5)
        if multi and not paired:
            g.add(42,"RandomNoise","原生随机噪声",(p,669,370,116),"prompt",
                  noise_seed=23803,control_after_generate="fixed")
        else:
            g.add(42,"T8MAGI2JointNoise","沿用原版双路种子",(p,669,370,116),"prompt",
                  seed=23803 if paired else 42,control_after_generate="fixed")
        steps=10 if paired else 8
        g.add(43,"BasicScheduler",f"原生基础调度 · {steps} 步",(p,855,370,193),"prompt",
              {"model":joint["model"]},scheduler="normal",steps=steps,denoise=1.)
        g.add(44,"KSamplerSelect","原生采样器选择 · Euler",(y,100,370,99),"sample",sampler_name="euler")
        if paired:
            g.add(47,"T8MAGI2PairedSchedule","后段增加采样点 · 音频二阶",(y,257,370,169),"sample",
                  {"guider":(4,0),"sigmas":(43,0)},power=1.25,video_ratio_cap=0.,audio_ratio_cap=1.20)
        g.add(45,"SamplerCustomAdvanced","原生高级采样器",(y,482 if paired else 263,370,181 if paired else 195),"sample",
              {"noise":(42,0),"guider":(47 if paired else 4,0),"sampler":(44,0),
               "sigmas":(47,1) if paired else (43,0),"latent_image":(4,1)})
        g.add(46,"T8MAGI2JointResult","读取首个输出 · 音视频与计时",(y,719 if paired else 550,370,166),"sample",
              {"model":joint["model"],"latent":(45,0)})
    elif action:
        prompt_wire = {}
        if reuse:
            g.add(54,"T8MAGI2PromptCache","保留各行提示词编码",(x,924,370,152),"model",
                  capacity_mib=64,revision=0)
            prompt_wire["prompt_cache"]=(54,0)
        g.add(3,"T8MAGI2PromptList","分镜提示词 · 每行对应一条短片",(x+450,100,370,692 if assigned else 930),"prompt",
              prompt_wire,text_encoder="auto",prompts=prompt)
        joint={"model":(2,0),"shots":(3,0)}
        if assigned:
            g.add(55,"T8MAGI2ShotSeeds","按提示顺序填三个种子",(x+450,875,370,143),"prompt",
                  {"shots":(3,0)},seeds="997, 4017, 23815")
            joint["shots"]=(55,0)
            g.add(40,"MarkdownNote","原样合并三组提示与种子",(y,100,370,213),"prompt",
                  text="飞鸟用 997，海浪用 4017，大提琴用 23815。每行输入对应一个种子。只替换其中一条时，保留其余两条的提示和种子。")
        elif mixed:
            g.add(40,"MarkdownNote","先看保真版，再补完整计算" if step_reuse else "每镜对比两种采样" if motion_pair else "只重算改动的分镜" if reuse else "每镜试三档" if compare else "文戏与武戏一起生成",(y,100,370,213),"prompt",
                  text=("填 4 先看打靶保真版。保留这张图和种子，把 selected_outputs 改成 3 再排队，得到相同输入的完整 16 步。需要直接对照时改成 3,4，按编号保存两条结果。" if step_reuse else
                        "同一句提示、同一个种子、同一张时间表。每组先保存完整 16 步，再保存 time_fidelity。第二条用 12 轮计算 16 个时刻，其中 4 次使用预测输入。按长棍、打靶、翻墙顺序保存。" if motion_pair else
                        "主持人完整 8 步。打靶 16 步分 12 轮，翻墙 25 步用反馈校正分 10 轮。优先保留动作时将最后一项改为 time_fidelity。清空 shot_profiles 即可恢复全量对照。" if grouped else
                        "第一轮跑完三镜后只改第一行，保持种子和顺序，查看下方报告。缓存命中时只重算第一镜 8 步，另外两镜直接取回画面与原声潜变量。全部三镜仍会解码保存。将 shot_cache_mib 设为 0 并执行可清空结果。" if reuse else
                        "shot_sizes 每行一项，用逗号分隔。第一镜主持人 512×288 跑 8 步。第二镜打靶 16 步和第三镜翻墙 25 步用 - 沿用 256×144。不同尺寸可接独立参考图，不能共用首帧。" if sized else
                        "compare 每条提示使用同一个种子分别跑完 8、16、25 步。一共生成九条。先看同一个动作的三个步数，再看下一个动作。"
                        if compare else "per_shot 每行提示对应一个步数。第一镜主持人 8 步，第二镜打靶 16 步，第三镜翻墙 25 步。改动提示行数时请一起修改步数列表。"))
        else:
            g.add(40,"MarkdownNote","比较 8、16、25 步",(y,100,370,213),"prompt",
                  text="先保存完整 16 步的三条结果。只改步数为 8 或 25，保留分辨率、种子、提示词顺序和 full。每条分镜独立采样，共用每一步的权重读取。")
    elif scenes:
        for i,(key,line) in enumerate(zip((3,33,34,35),(prompt,*NEXT_SHOTS)),1):
            g.add(key,"CLIPTextEncode",f"分镜 {i}  ·  正面条件",
                  (x+450,100+(i-1)*260,370,187),"prompt",text,text=line)
        for k,a,b,top,label in [(36,3,33,130,"前两镜"),(37,34,35,380,"后两镜"),(38,36,37,630,"按顺序合并")]:
            g.add(k,"ConditioningCombine",label,(x+900,top,370,110),"prompt",
                  {"conditioning_1":(a,0),"conditioning_2":(b,0)})
        g.add(39,"T8MAGI2NativeShot","转成四个独立分镜",(x+900,880,370,135),"prompt",{"positive":(38,0)})
        joint={"model":(2,0),"shots":(39,0)}
        g.add(40,"MarkdownNote","一个条件对应一条视频",(y,100,370,213),"prompt",
              text="每个正面条件生成独立分镜，种子按连接顺序递增。四条视频共用每一步的权重读取。\n\n"
                   "若要共用 Qwen 文本编码器的权重读取，可把 30 的「多行提示词编码」直接连到 shots。")
    else:
        g.add(3,"CLIPTextEncode","原生文本编码 · Qwen3.5",(y,100,370,215),"prompt",text,text="" if multi else prompt)
    sampler="T8MAGI2NativeShotSampler" if scenes or action else "T8MAGI2NativeBatchSampler" if seeds else "T8MAGI2NativeSampler"
    if mixed:
        g.add(4,"T8MAGI2MixedStepSampler","打靶分次对照 · 先 4 后 3" if step_reuse else "每镜两档 · 六条结果" if motion_pair else "同镜三档 · 九条结果" if compare else "按行分配步数 · 三条结果",
              (y,380,370,420),"sample",joint,width=256,height=144,seconds=2.,fps=12.5,
              layout="compare" if compare else "per_shot",step_counts="16, 16" if motion_pair else "8, 16, 25",
              seed=ACTION_SEED,control_after_generate="fixed",shot_sizes="512x288, -, -" if sized else "",
              selected_outputs="4" if step_reuse else "",shot_cache_mib=64 if reuse else 0,
              shot_profiles="full, time_fidelity" if motion_pair else "full, time_fidelity, time_feedback" if grouped else "",
              reuse_steps=step_reuse)
    elif not advanced and not standard:
        g.add(4,sampler,"逐镜种子 · 完整 8 步" if assigned else "动作对照 · 完整采样" if action else "四个独立种子 · 8 步" if seeds else "联合采样 · 8 步",(y,380,370,395),"sample",joint,
              width=848 if rapid or hangar else 640 if multi else 256,height=480 if rapid or hangar else 352 if multi else 144,
              seconds=rapid[1] if rapid else 5.0 if hangar else 2.0,fps=20. if rapid else 12.5,
              steps=16 if action and not assigned else 8,
              seed=997 if assigned else ACTION_SEED if action else 80041 if hangar else 23803 if multi else 42,control_after_generate="fixed",
              **({"variants":4} if seeds else {}),acceleration="time_feedback" if feedback else "full")
    if rapid:
        extra = ("显存权重缓存设为 0。计算和解码仍需显存。fitq_stream 尝试无损压缩部分缓存。先运行 64 的 5 秒版。" if rapid[3]==0
                 else "按当前可用显存分配权重缓存。显存紧张时打开 64，从 5 秒开始。")
        g.add(41,"MarkdownNote","缓存上限与实际用量",(x,942,370,166),"prompt",
              text=f"最多用 {rapid[2]} GiB 内存缓存权重，进程总用量会更高。{extra}")
    if (aligned or feedback) and not action:
        note = ("对照 27，使用相同的提示词、种子与完整 8 步。旋转分步进行，专家贡献按编号顺序求和。"
                "可和 35 的第一条比较。不同显卡及内核版本可能出现数值差异。"
                if aligned else
                "预览模式。8 个时刻共读取 4 轮，其中 4 个输入来自预测。上一轮的校正结果用于下一轮。"
                "同时开启较强专家筛选，可能改变主体、运动和声音。需要更高保真时切换到 34。")
        g.add(41,"MarkdownNote","核对计算顺序" if aligned else "预览与质量",(x,942,370,166),"prompt",text=note)
    result=46 if advanced or standard else 4
    g.add(20,"PreviewAny","查看路由与计时",(y,945 if paired else 865 if mixed else 840,370,157 if paired else 217 if mixed else 242),"sample",{"source":(result,1)})
    g.add(5,"T8MAGI2NativeVAELoader","分离画面与音频",(z,100,370,222),"output",{"samples":(result,0)},
          video_decoder="turbo_vae",audio_decoder="ear_vae.pyt",tile_size=256)
    g.add(28,"VAEDecode","原生 VAE 解码 · 视频",(z,400,370,92),"output",{"samples":(5,0),"vae":(5,1)})
    g.add(29,"VAEDecodeAudio","原生 VAE 解码 · 立体声",(z,573,370,92),"output",{"samples":(5,2),"vae":(5,3)})
    if refine:
        return refine_tail(g,name,mode,w)
    g.add(6,"CreateVideo","按原始帧率合成",(z,750,370,250),"output",
          {"images":(28,0),"audio":(29,0),"fps":(5,4)},fps=12.5,bit_depth="auto",
          color_space="sRGB",chroma_subsampling="auto",codec="none")
    g.add(7,"SaveVideo","保存 MP4",(w,100,370,485),"output",
          {"video":(6,0)},filename_prefix=f"video/MAGI2-T8/{mode}",format="mp4",
          **{"format.codec":"auto","codec":"auto"})
    g.add(21,"MarkdownNote","完整 8 步 · 原生时间轴" if rapid else "核对种子和保存顺序" if assigned else "逐项替换参考素材" if media_cache else "核对动作和声音" if action else "实验混合加载" if hybrid else "比较两种权重" if fitq else "保持参考图，修改文字" if vision else
          "原生 KSampler" if standard else "比较两种时间表" if paired else "接入模型 LoRA",(w,668,370,358),"prompt",
          text=(f"848×480，{int(rapid[1])} 秒，实验性 20 fps。输出 {int(rapid[1]*20)} 帧与 44.1 kHz 立体声。保留原始种子与全部专家，不插帧。\n\n"
                "默认八步均用 Sage Fine，覆盖全部键。检查报告中 sage_fine_calls 是否为 320。可用 dense 复核或另试 sage_sol_fast。\n\n"
                + ("只需 FITQ 主模型和通用编码解码组件。" if fitq else "使用 INT4-ConvRot 主模型和通用编码解码组件。")
                + "原生模型 LoRA 可接到加载器与采样器之间。"
          ) if rapid else ("需要完整的 INT4 和 FITQ 两套分片。保留 INT4 的注意力、路由和共享层，替换 36 层路由专家。结果可能与两套模型都不同。\n\n"
                +("与 28 和 45 对照，保持双图顺序和图像预算。" if multi else "可与 27 和 44 对照，保持相同种子。")
                +"\n\n逐专家选精度默认关闭。energy 按门控分配，av 还考虑输入和音画文字。开头轮次与固定层优先。\n\n要恢复 INT4，请断开替换专家节点，将读取策略的 swap 直接接到主加载器。"
          ) if hybrid else ("保真版按 16 步分 12 轮计算，其中 4 个输入来自预测。再跑完整 16 步时，前 8 轮满足整批命中条件可直接复用。\n\n"
                "看报告 reused_passes 和 full_passes。缓存保存在当前采样节点的 CPU 内存。清理节点或设置 0 MiB 后需重新计算。\n\n"
                "长棍用 2 再 1，翻墙用 6 再 5。要同步生成两版可以用工作流 60。"
          ) if step_reuse else ("默认每对共用前 9 个相同输入。分开后各自更新画面和声音。六条合计 16 轮读权重，运行时间请看报告。\n\n"
                "只看一组可把 selected_outputs 设为 3,4。只跑分组版本填 2,4,6。\n\n"
                "逐帧看棍梢、拳套接触和翻墙落地，听声音是否同步。改用 25,25 对比时保留 256×144。"
          ) if motion_pair else ("实验分组共读 12 轮权重，仍计算三镜全部 49 个时刻。其中 19 个输入来自预测，会改变动作和声音。\n\n"
                "打开 51 比较完整版本。查看第二镜的手靶、第三镜的落地动作和声音同步。\n\n"
                "三镜都用 256×144。分组会增加单轮显存。若空间有限，请用 selected_outputs 选择一镜。"
          ) if grouped else ("每镜有独立的提示和音视频时间表。步数用逗号分隔。每段 2 秒，保留所有专家和时刻。\n\n"
                "最长的分镜决定模型读取的轮数。25 轮只代表权重读取次数，合批还要处理多条画面与声音，整批完成后一起保存。\n\n"
                + ("先看长棍的三条，再看打靶的三条，最后是翻墙的三条。显存不足时可先只试 8 和 16 步。" if compare else
                   "保存顺序跟提示词一致。检查口型、手靶接触和落地动作。需要同一镜头的多档对照可打开工作流 52。")
          ) if mixed else ("三个镜头在每一步共用模型读取，分别计算注意力和噪声。视频按输入顺序保存。\n\n"
                "种子列表中的 - 沿用采样器的起始种子加该行序号减一。例如第二项改成 - 时用 998。清空列表可恢复全部连续种子。\n\n"
                "内存缓存上限为 20 GiB。采样报告可核对实际种子。"
          ) if assigned else ("种子 34761 至 34763，256×144，每段 2 秒。默认不用 LoRA，保留所有专家、稠密注意力和原始时间表。\n\n"
                "逐帧看长棍有没有断开，拳套和手靶的接触是否对应，翻墙时手脚有没有穿墙。听顿棍、击靶、落地等声音是否跟动作一起发生。\n\n"
                "若要比较加速算法，每次只改一个参数。"
          ) if action else ("实验权重。先完整下载并校验 MAGI-2-FITQ/2.25bpw。文本编码器、音视频解码器及音频统计沿用原有文件。\n\n"
                "本图保留所有专家和 8 次独立求值，不使用 LoRA。只更换了权重和读取后端。\n\n"
                +("请与 28 的双图结果比较。保持参考顺序、种子和完整图像预算。" if multi else
                  "请与 27 的单条结果比较。相同种子也可能产生不同的细节、运动和声音。"))
          if fitq else ("运行一次后只换第二张图。第一张图仍在缓存时，Qwen 视觉特征和 Wan 潜变量都会复用。\n\n"
                         "也可串联视频和声音参考。换配音时保留原画面的潜变量。调整参考顺序后记得同步修改图号。\n\n"
                         "启用 ComfyUI 节点缓存。两路共用 128 MiB 内存。修改 revision 可清空。文字、扩散与成片解码照常执行。")
          if media_cache else ("先运行一次，再保留相同的两张参考图，只改提示词后再次运行。\n\n"
                         "复用的是 Qwen 的视觉特征。文字编码、声音和采样正常计算。更换某张参考会重新处理该素材。\n\n"
                         "使用 ComfyUI 默认节点缓存。调高 revision 可重新建立缓存。关闭节点缓存或重启服务后从头计算。")
          if vision else ("将 MODEL、空负面条件和 LATENT 接到原生 KSampler。正面条件直接来自 CLIP 文本编码。\n\n"
                "保持 CFG 为 1，采样器为 euler，调度为 normal，降噪为 1。调整步数和种子即可。\n\n"
                "可在准备节点前串联原生「仅模型加载 LoRA」。完整对照时保持 LoRA 关闭。")
          if standard else ("实验设置。10 步均执行模型，不使用 LoRA。画面用 Euler，音频在中间 8 步进行二阶校正，开头和结尾使用 Euler。\n\n"
                "请保留原生调度器的 normal 与原生采样器的 euler。时间校正的两个输出要接到同一个高级采样器。\n\n"
                "对照时，保持提示词、双图顺序和种子不变。将 power 改为 1，两项比值上限均改为 0，就会按原始时间表采样。"
                if paired else "本图使用原生高级采样器。保留 euler 和 normal，完整采样时降噪为 1。画面和声音各自使用 MAGI-2 的时间表。请将同一份 MODEL 连接到联合采样准备、基础调度和结果读取。\n\n"
                + ("原生随机噪声与 MAGI-2 的种子规则不同。若要和 28 或 37 对照，换成 39 的音视频独立噪声，种子填 23803。"
                   if multi else "默认与 34 使用相同的噪声。可以直接换成原生随机噪声，但相同数字对应不同画面。可在 MODEL 输出后插入原生「仅模型加载 LoRA」。"))
          if advanced else ("本图默认不加载 LoRA。\n\n在紫色加载器与采样器之间插入原生「仅模型加载 LoRA」。"
                "也可使用「加载 LoRA」同时连接 MODEL 和 CLIP，将文字侧强度设为 0。"
                "选择与 MAGI-2 匹配的 `_comfy.safetensors` 文件。\n\n"
                "模型采用音视频联合求解。请保留 T8 联合采样节点。"
                "原生音频解码节点可能降低较响片段的音量。"))
    return g.canvas(name),g.api


def build(name, mode, prompt):
    if mode == "make_refmod":
        g = Graph()
        references(g,mode,prompt)
        g.group("03   预编码与本地保存",1240,470,1140,"model")
        g.add(19,"T8MAGI2EncodeReferences","Wan 2.2 只编码图片",(1265,100,420,166),"model",
              {"references":(11,0)},vae="Wan2.2_VAE.pth",audio_decoder="ear_vae.pyt",image_budget="original")
        g.add(20,"T8MAGI2ExportRefMod","选择包名并启用保存",(1265,350,420,155),"model",
              {"references":(11,0),"ref_latents":(19,0)},package_name="T8_aviator_fox",enabled=False)
        g.add(21,"PreviewAny","检查保存状态与视觉位置数",(1265,585,420,154),"output",{"source":(20,0)})
        g.add(22,"MarkdownNote","下次直接复用图片编码",(1265,810,420,265),"prompt",
              text="默认只做编码和预检。启用 enabled 会保存图片像素和对应的 Wan 2.2 潜变量。同名文件会保留。\n\n"
                   "刷新列表，打开 28 或 55。用「加载角色参考包」替换左侧多参编排与多参编码。references 接参考提示、预览和模型加载器，ref_latents 接联合采样。\n\n"
                   "提示词与 LoRA 不写入包内。视频和声音请在使用时另外接入。")
        return g.canvas(name),g.api
    if mode in RAPID or mode in ("host_text_native8","host_refs_native8","host_hangar_native8","host_shots_native8","host_seeds_native8",
                "host_aligned_native8","host_feedback_native8","host_raw_native8","host_av_native8",
                "host_advanced_native8","host_advanced_refs8","host_paired_refs10","host_ks_native8","host_ks_refs8",
                "host_fitq_native8","host_fitq_refs8","host_vision_refs8","host_media_refs8","host_action16",
                "host_hybrid_native8","host_hybrid_refs8","host_refine10","host_steps_per_shot","host_steps_compare",
                "host_step_sizes","host_hadamard_native8","host_refmod_native8","host_step_reuse","host_step_groups","host_motion_pair","host_round_reuse","host_shot_seeds"):
        return native_graph(name,mode,prompt)
    g = Graph()
    if mode == "progress":
        g.group("01   本地模型检查", 0, 435, 520, "model")
        g.add(1, "T8MAGI2Status", "读取 MAGI-2 下载进度", (25, 110, 380, 95), "model")
        g.add(3, "MarkdownNote", "查看实时进度", (25, 300, 380, 170), "model",
              text="每次点击运行都会刷新进度。读取本地分块和文件大小，无需显卡。\n\n下载器会在写入完整文件前校验哈希。若文件还在下载，先用 00 工作流检查多参素材。")
        g.group("02   已接收容量与缺少的分片", 465, 740, 520, "output")
        g.add(2, "PreviewAny", "进度与加载目录", (490, 110, 680, 345), "output", {"source": (1, 0)})
        return g.canvas(name), g.api
    # Reuse each 16-step baseline's input layout, duration and seed.
    base_mode, baseline = (LORA_BASES | NATIVE8_BASES).get(mode, (mode, int(name[:2])))
    comfy, lora = mode == "comfy_lora", mode in LORA_BASES
    steps = 8 if mode.endswith("_native8") else 6 if lora else 16
    aligned_four = mode == "ordered_aligned_four_native8"
    prompt_reuse = mode == "ordered_cached_four_native8"
    four = mode == "ordered_four_native8" or aligned_four or prompt_reuse
    lines = mode in ("lines_native8","ordered_lines_native8") or four
    shots = mode == "shots_native8" or lines
    tuned = mode in TIME_EXAMPLES
    method, policy = TIME_EXAMPLES.get(mode,("full","full"))
    preview = mode in ("single_native8","quality_native8","fast_native8","fidelity_native8") or shots or mode in ORDERED
    multi = base_mode in ("refs", "mixed", "both", "check")
    first, batch = base_mode in ("frame", "both"), base_mode in ("batch", "contact")
    contact = base_mode == "contact"
    width, height, seconds = (320, 192, 1.0) if batch else (640, 352, 2.0)
    if contact or preview:
        width, height, seconds = 256, 144, 2.0
    if multi:
        references(g, base_mode, prompt)
        if mode == "check":
            return g.canvas(name), g.api
    elif first:
        g.group("01   上传首帧", 0, 370, 1140, "source")
        g.add(8, "LoadImage", "首帧  ·  在这里换图", (25, 100, 320, 375), "source", image="aviator.jpg", upload="image")
        g.add(12, "MarkdownNote", "换图与构图", (25, 800, 320, 190), "source",
              text="上传一张图片。首帧将居中裁剪，请把主体放在画面中央。\n\n改变分辨率时，请同步修改首帧编码和采样的宽高。")
    if first:
        rect = (380, 970, 325, 145) if multi else (25, 560, 320, 155)
        g.add(18, "T8MAGI2EncodeFrame", "首帧编码  ·  对齐采样尺寸", rect, "source",
              {"image": (8, 0)}, vae="Wan2.2_VAE.pth", width=width, height=height)

    start, step = (1240, 3) if multi else ((400, 2) if first else (0, 1))
    g.group(f"{step:02}   模型与条件", start, 410, 1370 if tuned else 1140, "model")
    sample_start = start + 440
    if shots:
        step += 1
        group_name = "每行生成一条短片" if lines else "三段画面与声音"
        g.group(f"{step:02}   {group_name}", sample_start, 730, 1140, "prompt")
        sample_start += 760
    if lora:
        step += 1
        g.group(f"{step:02}   蒸馏 LoRA 与加载报告", sample_start, 510, 1140, "model")
        sample_start += 540
    g.group(f"{step + 1:02}   采样与耗时", sample_start, 410, 1140, "sample")
    g.group(f"{step + 2:02}   解码与成片", sample_start + 440, 450, 1140, "output")
    x, y, z = start + 25, sample_start + 25, sample_start + 465
    quantized = mode in ("mixed_lora", "refs_native8", "ref_quality_native8")
    title = "实验注意力  ·  可切换为 dense" if quantized else "内存与预取  ·  自动规划"
    g.add(1, "T8MAGI2BlockSwap", title, (x, 100, 360, 292), "model",
          experts_per_batch=0, token_chunk=0, prefetch=True, fast_grouped_mm=True,
          ram_cache_gb=-1, vram_cache_gb=-1, int4_kernel="aligned" if aligned_four else "auto",
          attention="sage_triton" if mode in ("refs_native8","ref_quality_native8") else "qk_int8" if quantized else "dense",
          io_profile="windows_nvme" if mode.endswith("_native8") else "system")
    offset = 235 if tuned else 0
    if tuned:
        g.add(27, "T8MAGI2ExpertPolicy", "专家路由与投影  ·  可恢复 full", (x, 450, 360, 170), "model",
              {"swap":(1,0)}, expert_policy=policy, io_window="wide256" if mode in ORDERED else "auto",
              ram_policy=ORDERED[mode][2] if mode in ORDERED else "standard",
              projection_policy="per_clip" if mode in ORDERED else "packed")
    g.add(2, "T8MAGI2ComfyLoader" if comfy else "T8MAGI2ModelLoader", "加载 INT4 ConvRot", (x, 450+offset, 360, 125), "model",
          {"swap": (27 if tuned else 1, 0)}, model="MAGI-2-INT4-ConvRot", keep_cache=False)
    text_in = {"references": (11, 0), "prompt": (13, 0)} if multi else {}
    if lines:
        phrases = [
            prompt,
            *NEXT_SHOTS,
            "固定镜头，近景，一位穿深色西装的成年大提琴手在舞台上拉琴，琴弓来回运动，能听见低沉而悠扬的大提琴声。",
            TEXT_PROMPT,
            "一辆橙色的老式小汽车驶过雨后的石板路，轮胎溅起一圈水花，听到引擎声由近及远。",
            "特写，红色纸风车在蓝天前顺风转动，光线透过纸面，能听见风车沙沙作响。",
        ]
        if four:
            phrases = phrases[:4]
        cache_wire = {}
        if prompt_reuse:
            g.add(54,"T8MAGI2PromptCache","提示词缓存 · 修改序号可清空",(x,890,360,150),"model",
                  capacity_mib=64,revision=0)
            cache_wire["prompt_cache"]=(54,0)
        g.add(3, "T8MAGI2PromptList", ("四" if four else "八")+"条提示词  ·  每行一条", (x+440, 110, 665, 735), "prompt",
              cache_wire,text_encoder="auto", prompts="\n".join(phrases))
        if prompt_reuse:
            g.add(28,"MarkdownNote","只重新编码有改动的提示词",(x+440,910,665,176),"prompt",
                  text="在同一工作流内更改一行，再次生成。未改动的提示词可复用 Qwen 编码。只缓存 CPU 条件，四条视频仍完整采样。宿主禁用节点缓存时，下一次运行会重新编码。")
        else:
            g.add(28, "MarkdownNote", "共用参考素材", (x, 700+offset, 360, 270), "model",
                  text="纯文字可直接运行。如需固定角色，将同一组参考素材的 references 和多参编码的 ref_latents 都接入多行提示词编码。每行支持 @图1、@视频1、@音频1。")
        cond = {"model": (2,0), "shots": (3,0)}
    elif shots:
        prompts = [
            ("瓷碗与水滴", prompt),
            ("树枝与鸟鸣", "清晨，一只黄绿色的小鸟从树枝上振翅飞走。镜头轻微跟拍，能听见两声清亮的鸟鸣和沙沙的树叶声。"),
            ("礁石与海浪", "海边的礁石，浪花迎面打来，白色水珠在阳光下飞溅。低角度固定镜头，能听到海浪拍打礁石的声音。"),
        ]
        g.add(28, "MarkdownNote", "每个分镜可单独接参考素材", (x, 720, 360, 240), "model",
              text="每个分镜的文本编码和多参编码使用同一组参考素材。\n\n"
                   "如需添加第四个分镜，复制一对编码和分镜节点，接入 previous，再将最后一组输出连接到采样器。")
        for j, (title, line) in enumerate(prompts):
            tid = (3, 23, 25)[j]
            sid = (22, 24, 26)[j]
            top = 110 + j * 340
            g.add(tid, "T8MAGI2TextEncode", f"0{j+1}  ·  {title}", (x+440, top, 355, 230), "prompt",
                  text_encoder="auto", prompt=line)
            links = {"text": (tid, 0)}
            if j:
                links["previous"] = (sid-2, 0)
            g.add(sid, "T8MAGI2Shot", f"加入分镜 0{j+1}", (x+850, top+35, 260, 130), "prompt", links)
        cond = {"model": (2,0), "shots": (26,0)}
    else:
        g.add(3, "T8MAGI2TextEncode", "多参文本编码" if multi else "编辑画面与声音提示词",
              (x, 640+offset, 360, 190 if multi else 385), "model", text_in, text_encoder="auto", prompt="" if multi else prompt)
        cond = {"model": lora_chain(g, x + 440, comfy) if lora else (2, 0), "text": (3, 0)}
    if first:
        cond["first_frame"] = (18, 0)
    if multi:
        g.add(19, "T8MAGI2EncodeReferences", "编码参考图像与声音", (x, 905+offset, 360, 165), "model",
              {"references": (11, 0)}, vae="Wan2.2_VAE.pth", audio_decoder="ear_vae.pyt",image_budget="original")
        cond["ref_latents"] = (19, 0)
    params = {"width": width, "height": height, "seconds": seconds, "fps": 12.5,
              "steps": steps, "seed": 23800 + baseline, "control_after_generate": "fixed"}
    if batch:
        params["variants"] = 12 if contact else 4
        if contact:
            params["seed"] = 42
    if preview:
        params["seed"] = 42
    sampler_type = "T8MAGI2ShotSampler" if shots else "T8MAGI2BatchSampler" if batch else "T8MAGI2Sampler"
    g.add(4, sampler_type, "分镜采样  ·  独立提示词" if shots else "批量采样  ·  多个种子" if batch else "音视频联合采样",
          (y, 100, 360, 400), "sample", cond, **params, acceleration=method)
    g.add(20, "PreviewAny", "查看采样报告", (y, 575, 360, 240), "sample", {"source": (4, 1)})
    tips = ("一次运行生成 4 条短片，分别保存。显存紧张时将 variants 降到 2。" if batch else
            "默认使用完整采样。切换加速策略前，建议保留同一种子与尺寸，比较细节、动作和耗时。")
    if four:
        tips = ("每行一条，水滴、飞鸟、海浪和播报分别保存，种子 42 到 45。每条都执行完整 8 步，"
                "共用权重读取，各自独立计算注意力和声音。增减至 2–12 行可改变整批大小。"
                "单条生成请用 15，首条短片需要等整批采样完成。")
        if aligned_four:
            tips = ("每行生成一条独立短片，种子 42–45。四条共享权重读取，按原有顺序分步旋转和求和，"
                    "全部进行 8 步完整路由。单条用 34，首条结果需等整批采样完成。")
    elif lines:
        tips = ("八个独立分镜分别保存，种子 42 到 49。每行一条，可增减至 2–12 行。"
                "每个分镜均执行 8 步。共享读取权重可缩短整批耗时，首条需等采样完成。显存不足时先减到 3 行。")
    elif shots:
        tips = ("按顺序分别生成 3 条视频，使用种子 42、43、44。每条有自己的提示词、注意力和声音。"
                "可在分镜节点挂接不同的参考潜变量。所有分镜共用尺寸、时长、步数、模型和 LoRA。")
    elif mode == "ordered_native8":
        tips = ("逐步更新，保留全部专家。使用此版本对照 23、24、25。分镜内独立投影。"
                "高频行缓存用内存保存模型权重。可选用副盘，无副本时直接从原模型读取。")
    elif mode == "ordered_quality_native8":
        tips = ("与 22 比较。保留所有专家，分 1、1、2、3、1 五轮计算 8 个时刻。"
                "三个时刻的输入采用预测，构图、动作或声音可能变化。双盘选项见 docs/storage.md。")
    elif mode == "ordered_ring_native8":
        tips = ("快速预览。8 个时刻分 1、1、3、3 四轮读取权重，含 4 个预测输入。轮换复用专家行。"
                "与 25 仅缓存策略不同，较强筛选可能改变构图和声音。保真优先请用 15。"
                "双盘设置见 docs/storage.md，单盘速度可能较低。")
    elif mode in ("ordered_medium_native8","ordered_fast_native8"):
        tips = ("实验设置。四轮计算 8 个时刻，其中四个输入来自预测。" +
                ("较强筛选省时，可能明显改变主体和声音。" if policy=="routing_high" else
                 "中等筛选会改变画面细节与声音。") +
                "保真优先请使用 22。单盘也可运行，双盘说明见 docs/storage.md。")
    elif mode == "fidelity_native8":
        tips = ("和 15 同条件。前 4 步顺序执行，第 5 到 7 步一起求值，最后一步单独处理。"
                "8 步共 6 轮读取，保留全部路由专家。第 6、7 步输入采用预测，细节和声音仍可能变化。")
    elif tuned:
        tips = (("实验模式。与 15 比较。4 轮读取，部分输入来自预测，并按路由权重筛选专家。"
                 "对细节或音色敏感时，将路由与采样都改回 full。") if policy != "full" else
                (f"与工作流 {'13' if multi else '15'} 比较。5 轮读取，保留全部路由，"
                 "8 个时间点中有 3 个使用预测状态。对细节或音色敏感时，将采样改回 full。"))
    elif preview:
        tips = "单条速度对照。种子 42，原生 8 步，无 LoRA。保留 full 即可用同一配置重测。"
    elif mode == "refs_native8":
        tips = ("原生 8 步，无需 LoRA。与 03 使用相同图片和种子。"
                "内置 `sage_triton` 保留全部注意力块。单独比较步数影响时可将其改成 `dense`。")
    elif mode == "contact_native8":
        tips = ("原生 8 步，无需 LoRA。与 07 使用相同提示词和种子 42 至 53，分别保存 12 条两秒小样。"
                "显存紧张时可先将 variants 降到 4。")
    elif mode == "mixed_lora":
        tips = ("与 04 同素材、同种子。实验选项 `qk_int8` 可能影响动作和细节。"
                "在「模型与条件」顶部把 attention 改成 `dense`，可单独对比注意力效果。")
    elif mode == "contact_lora":
        tips = ("与 07 同提示词、同种子 42 至 53。每条完整执行 6 步，分别保存 12 条两秒小样。"
                "显存紧张时可先将 variants 降到 4。")
    elif contact:
        tips = "一次生成 12 条两秒小样，使用种子 42 至 53。用 01 工作流放大重跑时，分辨率变化会改变构图。显存不足可先减到 4 条。"
    elif lora:
        tips = (f"保持 full 和 dense，完整执行 6 步。与工作流 {baseline:02} 使用相同的提示词和种子，"
                "可对比 16 步原版的细节、动作与耗时。")
    g.add(21, "MarkdownNote", f"{width} × {height}   ·   12.5 fps   ·   {params['steps']} 步", (y, 890, 360, 200), "sample",
          text=tips + "\n\n成片保存在 `ComfyUI/output/video/MAGI2-T8/`。")
    g.add(5, "T8MAGI2Decode", "解码视频与立体声", (z, 100, 400, 180), "output", {"samples": (4, 0)},
          video_decoder="turbo_vae", audio_decoder="ear_vae.pyt", tile_size=256)
    g.add(6, "CreateVideo", "合成画面和音轨", (z, 355, 400, 230), "output",
          {"images": (5, 0), "audio": (5, 1), "fps": (5, 2)}, fps=12.5, bit_depth="auto",
          color_space="sRGB", chroma_subsampling="auto", codec="none")
    g.add(7, "SaveVideo", "保存 MP4  ·  按序编号", (z, 660, 400, 440), "output",
          {"video": (6, 0)}, filename_prefix=f"video/MAGI2-T8/{mode}", format="mp4",
          **{"format.codec": "auto", "codec": "auto"})
    return g.canvas(name), g.api

def probe(number):
    args, = (item for item in EXAMPLES if item[0].startswith(f"{int(number):02d}_"))
    return build(*args)[1]
