"""T8 bindings adapted from ComfyUI-MAGI2Wrapper. No CUDA or model I/O on import."""
from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

if __package__:
    from .backend.t8_checkpoint import FITQ_MANIFEST, FITQ_NAME, FITQ_NAMES, FITQ_135_NAME, audio_stats
    from .backend.t8_rate import RATES, RATE_ERROR
else:
    from backend.t8_checkpoint import FITQ_MANIFEST, FITQ_NAME, FITQ_NAMES, FITQ_135_NAME, audio_stats
    from backend.t8_rate import RATES, RATE_ERROR


@contextmanager
def _stage_time(stage):
    """Report completed stages only. Do not log prompts, filenames or tensors."""
    start = time.perf_counter()
    yield
    logging.getLogger(__name__).info("T8 MAGI-2 %s完成，用时 %.3f 秒。",stage,time.perf_counter()-start)


_DEFAULTS = {
    "model": "MAGI-2-INT4-ConvRot",
    "text_encoder": "text_encoder",
    "video_decoder": "turbo_vae",
    "audio_decoder": "ear_vae.pyt",
    "vae": "Wan2.2_VAE.pth",
}


def _roots():
    import folder_paths

    try:
        extra = folder_paths.get_folder_paths("magi2")
    except KeyError:
        extra = ()
    return list(dict.fromkeys([*(Path(p) for p in extra), Path(folder_paths.models_dir) / "magi2",
                               Path(__file__).resolve().parent / "models" / "magi2"]))


def _text_roots():
    import folder_paths

    roots = _roots()
    for category in ("text_encoders", "clip"):
        try:
            roots.extend(Path(p) for p in folder_paths.get_folder_paths(category))
        except KeyError:
            pass
    roots.append(Path(folder_paths.models_dir) / "text_encoders")
    return list(dict.fromkeys(roots))


def _models(kind):
    """Match only children of configured roots, including user-installed symlinks."""
    if kind == "text_encoder":
        from .backend.encoders import discover
        return discover(_text_roots())
    result = {}
    roots = list(_roots())
    try:
        import folder_paths
    except ImportError:
        folder_paths = None
    if folder_paths and kind in ("model", "video_decoder", "vae", "audio_decoder"):
        categories = ("diffusion_models", "unet", "checkpoints") if kind == "model" else ("vae",)
        for category in categories:
            try:
                bases = list(folder_paths.get_folder_paths(category))
            except (AttributeError, KeyError):
                bases = []
            bases.append(Path(folder_paths.models_dir) / category)
            for base in bases:
                roots.extend((Path(base), Path(base) / "magi2"))
    for root in dict.fromkeys(roots):
        if not root.is_dir():
            continue
        # Some extra_model_paths.yaml entries point to the leaf directory.
        if kind == "model" and (root / FITQ_MANIFEST).is_file():
            _register_fitq(result, root)
        for child in root.iterdir():
            if child.name.startswith("."):
                continue
            if kind == "model":
                if child.name.casefold() == "magi-2-fitq":
                    for name in FITQ_NAMES:
                        variant = child / Path(name).name
                        if (variant / FITQ_MANIFEST).is_file():
                            _register_fitq(result, variant)
                if (child / FITQ_MANIFEST).is_file():
                    _register_fitq(result, child)
                    continue
                ok = (child / "model.safetensors.index.json").is_file() and (
                    (child / "audio_latent_stats.safetensors").is_file() or child.name.lower().startswith("magi")
                )
            elif kind == "video_decoder":
                ok = (child / "config.json").is_file() and (child / "model.safetensors").is_file()
            elif kind == "audio_decoder":
                ok = (child.is_file() and child.suffix.lower() == ".pyt") or (
                    child / "pretrained_weight" / "ear_vae_44k.pyt"
                ).is_file()
            elif kind == "vae":
                ok = child.is_file() and child.suffix.lower() == ".pth"
            else:
                raise KeyError(kind)
            if ok:
                existing = result.setdefault(child.name, child)
                if (kind == "model" and child.name == "MAGI-2-INT4-ConvRot" and existing != child
                        and _shard_score(child) > _shard_score(existing)):
                    result[child.name] = child
    return result


def _register_fitq(result, folder):
    name = next((n for n in FITQ_NAMES if folder.name.casefold() == Path(n).name), folder.name)
    first = result.setdefault(name, folder)
    if first != folder and _fitq_score(folder) > _fitq_score(first):
        result[name] = folder


def _fitq_score(folder):
    """Prefer an intact installed copy over a partial download in an earlier root.

    Only use these size checks to rank duplicate installations. The loader
    still validates metadata and all tensor headers before model execution.
    """
    required = ["core.safetensors", *(f"moe_layer_{i:02d}.safetensors" for i in range(2, 38))]
    try:
        if not (folder / "config.json").is_file() or not audio_stats(folder).is_file():
            return 0
        sizes = {name: (folder / name).stat().st_size for name in required}
        if min(sizes.values()) <= 8:
            return 0
    except OSError:
        return 0
    try:
        manifest = "fitq_135.json" if folder.name.casefold() == "1.35bpw" else "fitq_225.json"
        path = Path(__file__).resolve().parent / "tools" / manifest
        pinned = {Path(e["path"]).name: e["size"] for e in json.loads(path.read_text(encoding="utf-8"))}
        if all(size == pinned[name] for name, size in sizes.items()):
            return 2
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return 1


def _shards_present(folder):
    return ((folder / "audio_latent_stats.safetensors").is_file() and all(
        (folder / f"model-{i:05d}-of-00041.safetensors").is_file() for i in range(1, 42)))


def _shard_score(folder):
    """Prefer the complete pinned INT4 release if multiple roots contain it."""
    if not _shards_present(folder):
        return 0
    try:
        manifest = Path(__file__).resolve().parent / "tools" / "int4_r2v.json"
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        expected = [e for e in entries if Path(e["path"]).parent.name == _DEFAULTS["model"]
                    and e["source"].endswith((".safetensors", ".safetensors.index.json"))]
        if len(expected) == 43 and all((folder / Path(e["path"]).name).stat().st_size == e["size"]
                                       for e in expected):
            return 2
    except (OSError, KeyError, ValueError):
        pass
    return 1


def _choices(kind):
    preferred = _DEFAULTS[kind]
    # Preserve the existing preferred model when a second FITQ variant is added.
    options = sorted(_models(kind), key=lambda s: (s != preferred, kind == "model" and s == FITQ_135_NAME, s.casefold()))
    if kind == "text_encoder":
        # Old workflows used the literal folder name even on single-quant installs.
        return (list(dict.fromkeys(["auto", *options, preferred])),)
    # Keep examples openable even before the first download.
    return (options or [preferred],)


def _path(kind, name):
    # Never join a submitted workflow string to a filesystem path.
    options = _models(kind)
    if kind == "text_encoder" and (name == "auto" or (name == "text_encoder" and name not in options)):
        from .backend.encoders import check_files, automatic_order
        if not options:
            raise FileNotFoundError("Install Qwen3.5-27B in models/magi2 or models/text_encoders. "
                                    "For a smaller model run download.py --text-only --text-encoder q4_k_m.")
        for candidate in automatic_order(options):
            try:
                check_files(options[candidate])
            except (OSError, ValueError, KeyError):
                continue
            return options[candidate]
        check_files(next(iter(options.values())))
    if name not in options:
        raise FileNotFoundError(
            f"MAGI-2 {kind} {name!r} was not found. Check the files under "
            f"{', '.join(map(str, _roots()))} and refresh the model list."
        )
    return options[name]


def _check_paths(**names):
    try:
        for kind, name in names.items():
            if name is None:
                continue
            path = _path(kind, name)
            if kind == "model":
                from .backend.weights import inspect_checkpoint
                if not audio_stats(path).is_file():
                    return f"Missing audio_latent_stats.safetensors in {path}"
                inspect_checkpoint(path)
            if kind == "text_encoder":
                from .backend.encoders import check_files
                check_files(path)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        return str(error)
    return True


def _check_dimensions(width, height):
    for name, value in (("width", width), ("height", height)):
        if value is not None and (not isinstance(value, int) or value % 16 or not 64 <= value <= 2048):
            return f"MAGI-2 {name} must be a multiple of 16 from 64 to 2048. Got {value}."
    return True


def _prepare(gib):
    from comfy import model_management as mm

    mm.throw_exception_if_processing_interrupted()
    device = mm.get_torch_device()
    if getattr(device, "type", None) == "cuda":
        import torch
        if not torch.version.hip and torch.cuda.get_device_capability(device)[0] < 8:
            raise RuntimeError("MAGI-2 requires BF16 support. Use an NVIDIA Ampere or newer GPU.")
        from .backend.memory import trim_async_pool
        trim_async_pool(device)
    mm.free_memory(gib * 1024**3, device)
    return device, mm.throw_exception_if_processing_interrupted


def _dimensions():
    return {
        "width": ("INT", {"default": 640, "min": 64, "max": 2048, "step": 16}),
        "height": ("INT", {"default": 352, "min": 64, "max": 2048, "step": 16}),
    }


class MAGI2Status:
    CATEGORY = "MAGI-2/loading"
    FUNCTION = "check"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    DESCRIPTION = "离线查看 INT4 + R2V 与可选 FITQ 的分片及下载进度。只核对大小和分块记录，不读取权重。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    @classmethod
    def IS_CHANGED(cls):
        return float("nan")

    def check(self):
        from .tools.progress import progress, fitq_progress, FITQ_MANIFEST as large, FITQ_135_MANIFEST as small

        results = [progress(root) for root in _roots() if root.is_dir()]
        if not results:
            return ("没有找到 magi2 目录。请使用 tools/download_int4.py 安装。",)
        result = max(results, key=lambda r: r["received_bytes"])
        models = _models("model")
        chosen = models.get("MAGI-2-INT4-ConvRot")
        source = f"\n加载器使用的主模型目录  {chosen}" if chosen else ""
        info = result["root"] + "\n" + result["description"] + source
        for label, manifest in ((FITQ_NAME, large), (FITQ_135_NAME, small)):
            fit = models.get(label)
            folder = fit.parent if fit else next((p/"MAGI-2-FITQ" for p in _roots()
                                                    if (p/label).is_dir()), None)
            if folder is not None:
                info += "\n\n" + str(folder) + "\n" + fitq_progress(folder, manifest)["description"]
        return (info,)


def _direct_profile():
    """Shard reads with a queue on both systems. Linux falls back to pread."""
    if not sys.platform.startswith("linux"):
        return "windows_nvme"
    if __package__:
        from .backend import t8_posix_io
    else:
        from backend import t8_posix_io
    return "windows_nvme" if t8_posix_io.enabled() else "linux_pread"


class MAGI2BlockSwap:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "settings"
    DESCRIPTION = "Automatically fit packed weights and expert batches to the available memory. Set smaller limits to leave more room for other tasks."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "experts_per_batch": ("INT", {"default": 0, "min": 0, "max": 128,
                "tooltip": "Zero selects the batch size automatically. A positive value caps the number of experts loaded together."}),
            "token_chunk": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 32,
                "tooltip": "Zero selects a chunk size automatically. A positive value caps rows processed together."}),
            "prefetch": ("BOOLEAN", {"default": True,
                "tooltip": "Read the next batch into pinned host memory during GPU work. Disable to save RAM."}),
            "fast_grouped_mm": ("BOOLEAN", {"default": True,
                "tooltip": "Use grouped expert multiplication when supported. Disable to force the PyTorch fallback."}),
        }, "optional": {
            "ram_cache_gb": ("INT", {"default": -1, "min": -1, "max": 512, "step": 1,
                "tooltip": "-1 根据可用内存自动选择，0 关闭主机权重缓存，正数限制总缓存 GiB。搭配专家策略 fitq_auto 可自动常驻专家并在内存紧张时回收。 -1 auto, 0 off, positive values cap host cache in GiB."}),
            "vram_cache_gb": ("INT", {"default": -1, "min": -1, "max": 256, "step": 1,
                "tooltip": "−1 selects a VRAM budget automatically and skips caching on small GPUs. Zero disables caching. Positive values are limits in GiB."}),
            "int4_kernel": (["auto", "unpack", "fused", "approx", "w4a8", "dual8", "aligned"], {"default": "auto",
                "tooltip": "auto 自动选择。unpack 先解包。fused 尝试分块融合。aligned 按原版分步旋转与专家顺序求和，保留分块 INT4 矩阵乘。approx 延后缩放。w4a8 量化专家激活到 INT8。dual8 用第二组 INT8 保留激活残差。这三种近似选项均可能影响细节。无 Triton 时回退。"}),
            "attention": (["dense", "qk_int8", "sage_triton", "sage_fine", "sage_av", "sage_av_hadamard", "sage2", "sol_balanced", "sol_fast", "sage_sol", "sage_sol_fast",
                           "sparse_50", "sparse_80", "sparse_95",
                           "qk_int8_50", "qk_int8_80", "qk_int8_95"], {"default": "dense",
                "tooltip": "dense 为默认。sage_triton 按块量化，sage_fine 逐 token 量化，sage_av 前两步 dense，之后只量化视觉之间的注意力，保护音频、文本和首帧条件。sage_av_hadamard 在 sage_av 量化前对 Q、K 残差做同一正交变换。这四种和 qk_int8 都保留所有块，使用本地 Triton。sage2 需外部扩展。sage_sol 首尾使用 Sage，中间使用 Sol，sage_sol_fast 的中段筛选更强。sol_balanced / sol_fast 从第 3 步动态筛选，保护首帧条件、声音、文本与参考块。_50、_80、_95 是固定稀疏率。稀疏会影响动作与细节，短片不足 4096 个生成视频 token 时用 dense。"}),
            "io_profile": (["system","windows_nvme","buffered","auto_nvme","linux_pread"], {"default": "system",
                "tooltip": "推荐 auto_nvme。Windows 使用异步直读，Linux 使用 O_DIRECT 并行直读，模型盘不支持时自动改用普通读取。旧工作流的 windows_nvme 在 Linux 上效果相同。linux_pread 经系统页缓存读取 FITQ 专家，用于对照。启用预取后生效。system 沿用系统设置，buffered 关闭加速。"}),
        }}

    def settings(self, experts_per_batch, token_chunk, prefetch, fast_grouped_mm, ram_cache_gb=-1,
                 vram_cache_gb=-1, int4_kernel="auto", attention="dense", io_profile="system"):
        from .backend.memory import requested_limits

        options = requested_limits(experts_per_batch, token_chunk, prefetch, fast_grouped_mm,
                                   ram_cache_gb, vram_cache_gb)
        if io_profile == "auto_nvme":
            io_profile = _direct_profile()
        elif io_profile == "linux_pread" and not sys.platform.startswith("linux"):
            raise ValueError("linux_pread 只在 Linux 上可用。跨平台工作流请选 auto_nvme。")
        return (replace(options, int4_kernel=int4_kernel, attention=attention, io_profile=io_profile),)


class MAGI2FITQPrecision:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "settings"
    DESCRIPTION = ("插在显存与预取或专家策略之后，连接模型加载器。BF16 为原精度计算。"
                   "INT8 和 FP8 为实验性计算，可能改变动作、细节和声音。仅限已验证的 CUDA 环境，"
                   "其他环境保留 BF16。磁盘上的 FITQ 权重、LoRA 分支和采样步数均不变。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "swap": ("MAGI2_SWAP",),
            "dense": (["bf16","int8","fp8"], {"default":"bf16",
                "tooltip":"稠密层。INT8 或 FP8 使用逐行缩放。小批次和不满足对齐条件的行仍走 BF16。"}),
            "experts": (["bf16","int8","fp8"], {"default":"bf16",
                "tooltip":"专家层。INT8 支持 FITQ 1.35 和 2.25。FP8 仅适用于 1.35。需要启用 fast_grouped_mm。小分组保留原有分块融合。"}),
            "qk_rope": (["auto","torch"], {"default":"auto",
                "tooltip":"auto 自动检查 QK 归一化和 RoPE 融合。torch 仅关闭此融合，用于同种子对照。"}),
            "window": (["all","middle"], {"default":"all",
                "tooltip":"all 每步尝试加速。middle 首尾两步使用原生投影，仅中间步尝试加速。独立分镜等无法判断步数的场景保留原生计算。"})}}

    def settings(self, swap, dense="bf16", experts="bf16", qk_rope="auto", window="all"):
        return (replace(swap,fitq_dense=dense,fitq_experts=experts,fitq_qk_rope=qk_rope,
                        fitq_precision_window=window),)


class MAGI2ExpertPolicy:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "settings"
    DESCRIPTION = ("插在显存与预取和模型加载器之间。默认保留全部路由。减少专家会影响画面与声音，"
                   "建议固定种子并保留完整采样结果做比较。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "swap": ("MAGI2_SWAP",),
            "expert_policy": (["full", "routing_light", "routing_medium", "routing_high"], {
                "default": "full",
                "tooltip": "full 完整计算模型选中的专家。其余选项根据路由权重筛选，按顺序逐渐增加省略比例。不同分镜独立判断。"}),
            "io_window": (["auto", "standard", "exact", "wide128", "wide256"], {
                "default": "auto",
                "tooltip": "Windows NVMe 或 Linux FITQ 预取。standard 使用原批次。exact 合并读取并保持原计算顺序。wide128 和 wide256 增加内存和显存用量。auto 为完整路由选择 standard，为精简路由选择 exact。"}),
            "ram_policy": (["standard", "hot_rows", "compressed", "rotating_rows", "fitq_stream", "fitq_auto", "fitq_resident", "fitq_frequent"], {
                "default": "standard",
                "tooltip": "推荐使用 auto_nvme 和预取。Linux 支持 FITQ 自动、连续和频率缓存。Windows 另有如下选项。standard 缓存完整权重，hot_rows 优先保留首轮常用专家。rotating_rows 合并首轮读取，逐轮更新缓存，可配合 per_clip。compressed 无损压缩内存中的专家，首轮有额外开销。fitq_stream 为单独的 FITQ 模型预读共享层，并尝试无损压缩 BF16 矩阵。fitq_auto 根据实时可用内存自动设置连续专家缓存，内存紧张时释放部分缓存。显存与预取中的 ram_cache_gb 设为 -1 可自动选上限，0 关闭主机缓存，正数为上限。fitq_resident 手动优先保留连续专家，fitq_frequent 按首步频率选择。"}),
        }, "optional": {
            "projection_policy": (["packed", "per_clip"], {
                "default": "packed",
                "tooltip": "per_clip 使分镜及并行时刻的投影尺寸接近单条计算，减少舍入差异。共享权重读取，可能稍慢，不能保证逐像素一致。"}),
        }}

    def settings(self, swap, expert_policy="full", io_window="auto", ram_policy="standard",
                 projection_policy="packed"):
        if (ram_policy == "fitq_auto" and swap.io_profile == "system"
                and sys.platform.startswith("linux")):
            swap = replace(swap, io_profile=_direct_profile())
        if (io_window not in ("auto","standard") or ram_policy != "standard") and (
                swap.io_profile not in ("windows_nvme","linux_pread") or not swap.prefetch):
            raise ValueError("请启用预取并选择 auto_nvme。旧工作流可继续使用 windows_nvme。")
        resident = {"fitq_auto":"auto", "fitq_resident":"heads", "fitq_frequent":"frequency"}.get(ram_policy,"off")
        return (replace(swap, expert_policy=expert_policy, io_window=io_window, fitq_residency=resident,
                        ram_policy="fitq_stream" if resident!="off" else ram_policy,
                        projection_policy=projection_policy),)


class MAGI2FitqExperts:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "settings"
    DESCRIPTION = ("实验混合加载。插在读取策略和 INT4 加载器之间。只替换路由专家。"
                   "需要同时安装完整 INT4 和 FITQ，输出可能与两者都有差异。断开此节点可恢复原模型。")

    @classmethod
    def INPUT_TYPES(cls):
        from .backend.t8_hybrid import PRIORITIES
        return {"required":{"swap":("MAGI2_SWAP",),"expert_model":([FITQ_NAME],)},
                "optional":{
                    "int4_opening":("INT",{"default":0,"min":0,"max":25,
                         "tooltip":"开头多少轮用原始 INT4 专家。分组时一轮可以包含多个时刻。0 表示从第一轮开始混合。"}),
                    "int4_layers":("STRING",{"default":"",
                         "tooltip":"始终保留 INT4 的专家层。按分片上的 2 到 37 填写，例如 2-7, 14。留空表示不固定保留。"}),
                    "int4_priority":(list(PRIORITIES),{"default":"off",
                         "tooltip":"实验。每步、每层、每个镜头独立选择高精度专家。energy 按各头的门控能量分配，av 综合输入和音画文字。数字是每层名额上限。使用 CUDA 预取、逐镜投影和对齐归约。开头轮次和固定层优先。"})}}

    @classmethod
    def VALIDATE_INPUTS(cls,expert_model=None,int4_opening=0,int4_layers="",int4_priority="off"):
        from .backend.t8_hybrid import check_precision,parse_layers,priority
        try:
            priority(int4_priority)
            check_precision(parse_layers(int4_layers),int4_opening)
        except ValueError as exc:
            return str(exc)
        if expert_model is not None and expert_model!=FITQ_NAME:
            return "请选择 MAGI-2 FITQ 2.25bpw 专家。"
        return _check_paths(model=expert_model)

    def settings(self,swap,expert_model,int4_opening=0,int4_layers="",int4_priority="off"):
        from .backend.t8_hybrid import check_precision,parse_layers,priority
        if priority(int4_priority) and not swap.prefetch:
            raise ValueError("逐专家选精度需要开启模型预取。")
        layers=parse_layers(int4_layers)
        check_precision(layers,int4_opening)
        from .backend.t8_checkpoint import inspect_fitq
        if expert_model!=FITQ_NAME:
            raise ValueError("仅支持 MAGI-2 FITQ 2.25bpw 专家。")
        files=inspect_fitq(_path("model",expert_model))
        return (replace(swap,expert_banks=tuple(map(str,files[3:39])),
                        int4_opening=int4_opening,int4_layers=layers,int4_priority=int4_priority),)


class MAGI2ModelLoader:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = "Check the selected MAGI-2 transformer shards. Weight data is read on demand by the sampler."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": _choices("model")}, "optional": {
            "swap": ("MAGI2_SWAP",),
            "keep_cache": ("BOOLEAN", {"default": False,
                "tooltip": "Retain the selected RAM and VRAM caches between clips. Only for dedicated machines with spare memory. Clear ComfyUI’s node cache to release them."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        return _check_paths(model=model)

    def load(self, model, swap=None, keep_cache=False):
        from .backend.weights import inspect_checkpoint
        from .backend.memory import requested_limits

        root = _path("model", model)
        if not audio_stats(root).is_file():
            raise FileNotFoundError(f"Missing audio_latent_stats.safetensors in {root}")
        swap = swap or requested_limits()
        if getattr(swap,"expert_banks",()):
            from .backend.t8_hybrid import source
            source(root,swap.expert_banks)
        loaded = (root, swap, inspect_checkpoint(root))
        if keep_cache and (swap.ram_cache_gb or swap.vram_cache_gb):
            from .backend.session import WeightSession
            loaded += (WeightSession(),)
        return (loaded,)


class MAGI2ComfyLoader(MAGI2ModelLoader):
    RETURN_TYPES = ("MODEL",)
    DESCRIPTION = "加载分片，输出给 ComfyUI 的「仅模型加载 LoRA」。接 T8 的 MODEL 转回节点再采样。仅支持 T8 引擎。"

    def load(self, model, swap=None, keep_cache=False):
        from .backend.t8_model_bridge import to_comfy
        return (to_comfy(super().load(model, swap, keep_cache)[0]),)


class MAGI2ToModel:
    CATEGORY = "T8/MAGI-2/加载"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "wrap"
    DESCRIPTION = "把现有 T8 MAGI-2 模型接到原生 LoraLoaderModelOnly，可继续叠加 LoRA。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MAGI2_MODEL",)}}

    def wrap(self, model):
        from .backend.t8_model_bridge import to_comfy
        from .backend.t8_lora import split_model
        split_model(model)
        return (to_comfy(model),)


class MAGI2FromModel:
    CATEGORY = "T8/MAGI-2/加载"
    RETURN_TYPES = ("MAGI2_MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "unwrap"
    DESCRIPTION = "读取原生 LoRA 补丁。仅接收由 T8 创建的 MODEL，返回 T8 采样器使用的分片模型。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    def unwrap(self, model):
        from .backend.t8_model_bridge import from_comfy
        from .backend.t8_lora import with_patches
        original, patches = from_comfy(model)
        loaded = with_patches(original, patches)
        report = dict(source="ComfyUI MODEL", native_targets=len(patches),
                      native_pairs=sum(map(len, patches.values())), total_targets=len(loaded[4]),
                      patched_layers=sorted({int(k.split(".")[2]) for k in loaded[4]}))
        return loaded, json.dumps(report, indent=2)


class MAGI2LoRA:
    CATEGORY = "T8/MAGI-2/加载"
    RETURN_TYPES = ("MAGI2_MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "apply"
    DESCRIPTION = "读取 MAGI-2 投影 LoRA，可串联。原版 DMD2 v3 g0042 经文件校验后自动排除易引起色斑的四层。强度 0 旁路。"

    @classmethod
    def INPUT_TYPES(cls):
        if __package__:
            from .backend.t8_dmd import CLEAN_NAME, G0042
        else:
            from backend.t8_dmd import CLEAN_NAME, G0042
        default = G0042
        try:
            import folder_paths
            names = [n for n in folder_paths.get_filename_list("loras") if n.lower().endswith(".safetensors")]
        except (ImportError, AttributeError, KeyError):
            names = []
        if CLEAN_NAME in names:
            default = CLEAN_NAME
        return {"required": {
            "model": ("MAGI2_MODEL",),
            "lora_name": (sorted(names, key=lambda n:(n != default, "magi2" not in n.lower(), n)) or [default],),
            "strength": ("FLOAT", {"default":1.0, "min":-10.0, "max":10.0, "step":0.01,
                "tooltip":"设为 0 关闭。DMD2 建议强度 1.0，先试 6 或 8 步。对照原生采样时关闭。"}),
            "strict": ("BOOLEAN", {"default":True, "tooltip":"拒绝无法识别的键。关闭后在报告中列出跳过项。形状不符仍会报错。"}),
        }}

    @staticmethod
    def _file(name):
        import folder_paths
        if not name.lower().endswith(".safetensors") or name not in folder_paths.get_filename_list("loras"):
            raise FileNotFoundError(f"请先将 MAGI-2 LoRA 放入 ComfyUI/models/loras 并刷新列表。{name}")
        return Path(folder_paths.get_full_path_or_raise("loras", name))

    @classmethod
    def IS_CHANGED(cls, lora_name, strength, **kwargs):
        if strength == 0:
            return 0
        stat = cls._file(lora_name).stat()
        return (stat.st_mtime_ns, stat.st_size)

    def apply(self, model, lora_name, strength=1., strict=True):
        from .backend.t8_lora import read, with_patches
        if strength == 0:
            return model, json.dumps({"bypassed":True})
        patches, report = read(self._file(lora_name), strength, strict)
        loaded = with_patches(model, patches)
        report.update(total_targets=len(loaded[4]), total_pairs=sum(map(len, loaded[4].values())))
        return loaded, json.dumps(report, ensure_ascii=False, indent=2)


class MAGI2NativeLoRA(MAGI2LoRA):
    RETURN_TYPES = ("MODEL", "STRING")
    DESCRIPTION = "直接在 T8 的 MODEL 上加载 MAGI-2 原始或已转换 LoRA。可接原生仅模型加载 LoRA，强度为 0 时旁路。"

    @classmethod
    def INPUT_TYPES(cls):
        values = super().INPUT_TYPES()
        values["required"]["model"] = ("MODEL",)
        values["required"]["lora_name"] = (["（未选择）", *values["required"]["lora_name"][0]],)
        values["required"]["strength"][1]["default"] = 0.
        return values

    def apply(self, model, lora_name, strength=0., strict=True):
        from .backend.t8_lora import read, split_model
        from .backend.t8_model_bridge import append_to_comfy, from_comfy
        if strength == 0:
            return model, json.dumps({"bypassed":True})
        handle, previous = from_comfy(model)
        base = split_model(handle)[4]
        patches, report = read(self._file(lora_name), strength, strict)
        result = append_to_comfy(model, patches)
        active = {k for k,v in patches.items() if v[0][2]}
        report.update(total_targets=len(set(base) | set(previous) | active),
                      total_pairs=sum(map(len,base.values())) + sum(map(len,previous.values())) + len(active))
        return result, json.dumps(report, ensure_ascii=False, indent=2)


class MAGI2VisualCache:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("T8MAGI2_VISUAL_CACHE",)
    RETURN_NAMES = ("vision_cache",)
    FUNCTION = "create"
    DESCRIPTION = ("连接加载器时复用各项参考的 Qwen 视觉特征。连接参考编码时复用图像、视频和声音的潜变量。共用内存上限。"
                   "不保留大模型权重。修改序号可丢弃旧缓存，容量为 0 时关闭。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "capacity_mib":("INT",{"default":128,"min":0,"max":1024,"step":16,
                                  "tooltip":"用于视觉特征和多参潜变量的 CPU 内存总上限，单位 MiB。"}),
            "revision":("INT",{"default":0,"min":0,"max":2**31-1,
                              "tooltip":"切换到新缓存，旧缓存随宿主释放。"}),
        }}

    def create(self,capacity_mib=128,revision=0):
        from .backend.t8_vision_cache import VisualCache
        return (VisualCache(capacity_mib),)


class MAGI2PromptCache:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("T8MAGI2_PROMPT_CACHE",)
    RETURN_NAMES = ("prompt_cache",)
    FUNCTION = "create"
    DESCRIPTION = ("在 CPU 内存中保留已编码的 Qwen 条件。修改一行时只重算变化的分镜。"
                   "不会写入文件。可接到加载器、提示词或多行编码，修改序号可换用空缓存。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "capacity_mib":("INT",{"default":64,"min":0,"max":1024,"step":16,
                                   "tooltip":"仅限制缓存内的提示词特征，单位 MiB。0 关闭。"}),
            "revision":("INT",{"default":0,"min":0,"max":2**31-1,
                               "tooltip":"修改后生成新缓存。宿主释放旧节点时清理旧缓存。"}),
        }}

    def create(self,capacity_mib=64,revision=0):
        from .backend.t8_prompt_cache import PromptCache
        return (PromptCache(capacity_mib),)


class MAGI2TextEncode:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_TEXT",)
    RETURN_NAMES = ("text",)
    FUNCTION = "encode"
    DESCRIPTION = "Auto finds installed Qwen3.5-27B encoders. Select a folder or GGUF file to override it. Connect optional R2V references to condition Qwen on ref_1, ref_2, ..."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": _choices("text_encoder"),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
        }, "optional": {
            "references": ("MAGI2_REFERENCES", {
                "tooltip": "Optional ordered R2V references (ref_1, ref_2, ...). Also accepts @ImageN/@VideoN/@AudioN/@RefN aliases.",
            }),
            "vision_cache": ("T8MAGI2_VISUAL_CACHE",),
            "prompt_cache": ("T8MAGI2_PROMPT_CACHE",),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, text_encoder=None):
        return _check_paths(text_encoder=text_encoder)

    def encode(self, text_encoder, prompt, references=None, vision_cache=None, prompt_cache=None):
        from comfy.utils import ProgressBar
        from .backend.text import encode_text, FEATURE_LAYER

        path = _path("text_encoder", text_encoder)
        reserve = 5 if (references is not None and getattr(references, "has_visual", False)) else 3
        device, interrupt = _prepare(reserve)
        bar = ProgressBar(FEATURE_LAYER + 1)
        with _stage_time("提示词编码"):
            return (encode_text(path, prompt, device, interrupt=interrupt, progress=bar.update_absolute,
                                roots=_text_roots(), references=references, vision_cache=vision_cache,
                                prompt_cache=prompt_cache),)


class MAGI2ReferenceImage:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_REFERENCES",)
    RETURN_NAMES = ("references",)
    FUNCTION = "add"
    DESCRIPTION = "Add one or more reference images in slot order (ref_1, ref_2, ...). Each image in a batch becomes an independent reference slot. Chain via references."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {
                "tooltip": "One or more reference images. Each image in a batch becomes an independent ordered reference slot.",
            }),
        }, "optional": {
            "references": ("MAGI2_REFERENCES", {"tooltip": "Optional previous reference chain to append after."}),
            "image_2": ("IMAGE", {"tooltip": "Optional additional reference image or batch appended after image."}),
            "image_3": ("IMAGE", {"tooltip": "Optional additional reference image or batch appended after image_2."}),
            "image_4": ("IMAGE", {"tooltip": "Optional additional reference image or batch appended after image_3."}),
        }}

    def add(self, image, references=None, image_2=None, image_3=None, image_4=None):
        from .backend.references import append_image_references

        return (append_image_references(image, image_2, image_3, image_4, previous=references),)


class MAGI2ReferenceVideo:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_REFERENCES",)
    RETURN_NAMES = ("references",)
    FUNCTION = "add"
    DESCRIPTION = "Add a reference video (2-30 s) from a ComfyUI VIDEO or IMAGE frames + fps, optionally paired with audio. Chain via references."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "fps": ("FLOAT", {
                "default": 12.5, "min": 1.0, "max": 120.0, "step": 0.5,
                "tooltip": "Frame rate of connected frames. Ignored when a ComfyUI VIDEO input supplies its own frame rate.",
            }),
            "include_video_audio": ("BOOLEAN", {
                "default": True,
                "tooltip": "Use the VIDEO input's embedded audio track when no separate audio input is connected.",
            }),
        }, "optional": {
            "references": ("MAGI2_REFERENCES", {"tooltip": "Optional previous reference chain to append after."}),
            "video": ("VIDEO", {"tooltip": "Optional ComfyUI VIDEO input (e.g. Load Video), 2-30 s."}),
            "frames": ("IMAGE", {"tooltip": "Optional image-frame sequence [T, H, W, 3] at fps, 2-30 s. Use instead of video."}),
            "audio": ("AUDIO", {"tooltip": "Optional paired audio track for this video. Overrides embedded video audio."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, fps=None):
        import math
        if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float))
                                or not math.isfinite(fps) or fps <= 0):
            return "Reference video fps must be positive and finite."
        return True

    def add(self, fps, include_video_audio, references=None, video=None, frames=None, audio=None):
        from .backend.references import append_video_reference

        return (append_video_reference(
            video=video, frames=frames, fps=float(fps), audio=audio,
            include_video_audio=bool(include_video_audio), previous=references,
        ),)


class MAGI2ReferenceAudio:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_REFERENCES",)
    RETURN_NAMES = ("references",)
    FUNCTION = "add"
    DESCRIPTION = "Add a standalone reference audio clip (2-30 s) in slot order. Chain via references."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "Standalone reference audio track (2-30 s)."}),
        }, "optional": {
            "references": ("MAGI2_REFERENCES", {"tooltip": "Optional previous reference chain to append after."}),
        }}

    def add(self, audio, references=None):
        from .backend.references import append_audio_reference

        return (append_audio_reference(audio, previous=references),)


class MAGI2RefModLoader:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_REFERENCES", "MAGI2_REF_LATENTS", "STRING")
    RETURN_NAMES = ("references", "ref_latents", "slots")
    FUNCTION = "load"
    DESCRIPTION = ("从 models/magi2_refmods 读取 MAGI-2 角色参考包，按选图顺序复用预编码的 Wan 2.2 潜变量。"
                   "上游已有参考时同时连接 references 和 ref_latents。输出第一路接参考提示和模型加载器，第二路接联合采样。")

    @staticmethod
    def _reader():
        if __package__:
            from .backend import t8_refmod
        else:
            from backend import t8_refmod
        return t8_refmod

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "refmod": (cls._reader().names(),),
            "picks": ("STRING", {"default": "", "tooltip": "留空使用全部图片，3,1 表示先用包内图 3 再用图 1。"}),
            "position": (["append","prepend"], {"default": "append",
                         "tooltip": "append 追加在已有参考之后，prepend 插入到最前。请核对新的参考编号。"}),
        }, "optional": {
            "references": ("MAGI2_REFERENCES",),
            "ref_latents": ("MAGI2_REF_LATENTS",),
        }}

    @classmethod
    def IS_CHANGED(cls, refmod, **kwargs):
        return cls._reader().stamp(refmod)

    def load(self, refmod, picks="", position="append", references=None, ref_latents=None):
        bundle, encoded, sources = self._reader().read(refmod,picks,position,references,ref_latents)
        return bundle, encoded, t8_refs._report(bundle,sources)


class MAGI2ExportRefMod:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    DESCRIPTION = ("只保存图片组。请接入同一组图片和多参编码。开启 enabled 后在 models/magi2_refmods "
                   "创建新包，含原图像素和预编码潜变量，不覆盖已有文件。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "references": ("MAGI2_REFERENCES",),
            "ref_latents": ("MAGI2_REF_LATENTS",),
            "package_name": ("STRING", {"default":"T8_reference"}),
            "enabled": ("BOOLEAN", {"default":False}),
        }}

    def save(self, references, ref_latents, package_name, enabled=False):
        report=MAGI2RefModLoader._reader().export(package_name,references,ref_latents,enabled=enabled)
        return {"ui":{"text":[report]}, "result":(report,)}


class MAGI2EncodeReferences:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_REF_LATENTS",)
    RETURN_NAMES = ("ref_latents",)
    FUNCTION = "encode"
    DESCRIPTION = ("用 Wan 2.2 VAE 编码图片和视频，用 EAR-VAE 编码声音。"
                   "接入复用节点后按素材保留潜变量。只调整顺序时沿用已缓存内容，重新配对声音与视频。")

    @classmethod
    def INPUT_TYPES(cls):
        from .backend.references import IMAGE_BUDGETS
        return {"required": {
            "references": ("MAGI2_REFERENCES",),
            "vae": _choices("vae"),
            "audio_decoder": _choices("audio_decoder"),
        }, "optional": {
            "image_budget": (list(IMAGE_BUDGETS), {"default": "original",
                "tooltip": "每张参考图的 VAE token 上限。original 保留原始约 4096 格。较低值可省显存和时间，可能改变构图与人物细节。不会缩小 Qwen 的输入、视频参考或首帧。"}),
            "vision_cache": ("T8MAGI2_VISUAL_CACHE", {"tooltip":"可与 Qwen 共用。只重新编码变动或已被缓存淘汰的素材。"}),
        }}

    def encode(self, references, vae, audio_decoder, image_budget="original", vision_cache=None):
        from comfy.utils import ProgressBar
        from .backend.media import encode_references
        from .backend.references import ReferenceBundle, split_groups

        if not isinstance(references, ReferenceBundle):
            raise TypeError(f"Expected MAGI2_REFERENCES bundle, got {type(references).__name__}")
        vae_path = _path("vae", vae) if references.has_visual else None
        audio_path = _path("audio_decoder", audio_decoder) if references.has_audio else None
        images, videos, audios, _ = split_groups(references.groups)
        total = max(1, len(images) + len(videos) + len(audios))
        extra = {}
        if vision_cache is None:
            device, interrupt = _prepare(4)
        else:
            from comfy import model_management as mm
            interrupt = mm.throw_exception_if_processing_interrupted
            interrupt()
            device = mm.get_torch_device()
            def activate():
                if _prepare(4)[0] != device:
                    raise RuntimeError("参考编码设备发生改变，请重新执行。")
            extra.update(vision_cache=vision_cache, prepare=activate)
        bar = ProgressBar(total)
        latents = encode_references(
            references, vae_path, audio_path, device, interrupt=interrupt, progress=bar.update_absolute,
            image_budget=image_budget, **extra,
        )
        interrupt()
        return (latents,)


class MAGI2EncodeFrame:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_FRAME",)
    RETURN_NAMES = ("first_frame",)
    FUNCTION = "encode"
    DESCRIPTION = "Center-crop and encode the first image with the Wan 2.2 VAE. Match the sampler's width and height."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "vae": _choices("vae"), **_dimensions()}}

    @classmethod
    def VALIDATE_INPUTS(cls, vae=None, width=None, height=None):
        dims = _check_dimensions(width, height)
        return _check_paths(vae=vae) if dims is True else dims

    def encode(self, image, vae, width, height):
        from .backend.media import encode_frame

        path = _path("vae", vae)
        device, interrupt = _prepare(4)
        frame = encode_frame(path, image, width, height, device)
        interrupt()
        return (frame,)


class MAGI2Sampler:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_SAMPLES", "STRING")
    RETURN_NAMES = ("samples", "report")
    FUNCTION = "run"
    DESCRIPTION = "Generate video and audio latents together. Optional first frame and R2V reference latents condition the clip."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_MODEL",),
            "text": ("MAGI2_TEXT",),
            **_dimensions(),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 30.0, "step": 0.1,
                "tooltip": "16 and 20 fps round to the nearest frame. Other rates round up to a supported frame count."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 12.5, "max": 25.0, "step": 0.5, "round": 0.1,
                "tooltip": "支持 12.5、16、20、25 fps。16 和 20 为实验性原生采样，解码后按时长同步裁剪画面和音频，无需插帧。"}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
        }, "optional": {
            "first_frame": ("MAGI2_FRAME",),
            "ref_latents": ("MAGI2_REF_LATENTS", {
                "tooltip": "Optional encoded R2V references from MAGI-2 Encode References.",
            }),
            "acceleration": (["full", "adaptive", "draft", "time_quality", "time_fast", "time_fidelity", "time_feedback"], {"default": "full",
                "tooltip": "full 逐步采样。单条八步时，time_fidelity 保留前半段和末步，读取 6 轮。time_quality 读取 5 轮。time_fast 和 time_feedback 读取 4 轮，后者会把修正后的速度带入下一组。时间并行使用部分预测输入，可能改变细节和声音。adaptive 和 draft 可跳过部分模型计算。"}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, width=None, height=None, fps=None):
        if fps is not None and fps not in RATES:
            return RATE_ERROR
        return _check_dimensions(width, height)

    def run(self, model, text, width, height, seconds, fps, steps, seed, first_frame=None, ref_latents=None,
            acceleration="full", variants=1, *, advanced=None, shot_plan=None, step_cache=None):
        from comfy.utils import ProgressBar
        from .backend.references import reference_token_count, validate_reference_latents
        from .backend.sampler import lengths, sample
        from .backend.memory import activation_reserve, plan_clip
        from .backend.t8_time import plan as clock_plan

        if isinstance(self, MAGI2BatchSampler):
            if type(variants) is not int or not (1 if shot_plan is not None else 2) <= variants <= 12:
                raise ValueError("批量采样需要 2–12 个种子。单条视频请使用普通采样节点。")
        elif variants != 1:
            raise ValueError("多个种子请使用 T8 批量采样节点。")
        from .backend.t8_lora import split_model
        from .backend.t8_lora_runtime import use_loras
        root, swap, files, session, patches = split_model(model)
        if shot_plan is not None and swap.expert_policy != "full":
            raise ValueError("分镜独立步数需要每条完整计算，请在专家路由节点选择 full。")
        if fps not in RATES:
            raise ValueError(RATE_ERROR)
        if first_frame is not None and tuple(first_frame.shape[-2:]) != (height // 16, width // 16):
            h, w = first_frame.shape[-2:]
            raise ValueError(f"First frame is {16*w} × {16*h}, sampler is {width} × {height}. "
                             "Use matching dimensions in Encode First Frame and Sampler.")
        if ref_latents is not None:
            validate_reference_latents(ref_latents)
        t, a = lengths(seconds, fps)
        base = t * (height // 16) * (width // 16) + a
        clocks = max(clock_plan(acceleration, steps, variants))
        simultaneous = variants * clocks
        if shot_plan is not None:
            lengths_per_shot = shot_plan.lengths(text,t,a,width,height)
            shot_plan = shot_plan.dispatch(lengths_per_shot, swap.attention,opening=getattr(swap,"int4_opening",0))
            tokens, simultaneous = shot_plan.peak(lengths_per_shot)
        elif isinstance(self, MAGI2ShotSampler):
            tokens = sum(text.tokens(base)) * clocks
        else:
            tokens = (base + len(text) + reference_token_count(ref_latents)) * simultaneous
        device, interrupt = _prepare(activation_reserve(tokens))
        if simultaneous > 1 and device.type == "cuda":
            from .backend.weights import _cuda_headroom, _GIB
            retained = session.retained_gib(device)[1] if session is not None else 0
            free = _cuda_headroom(device) / _GIB + retained
            # Reject only a provably oversized activation, not the conservative
            # 8 GiB weight-cache reserve used by the planner on small cards.
            need = tokens * (24576 * 2 + 8192 * 2 + 2 * 1024 * 2) / _GIB
            if free < need:
                raise RuntimeError(f"并行采样至少需要 {need:.1f} GiB，当前可用 {free:.1f} GiB。"
                                   "请改用 full，或减少 variants、时长、参考数量或分辨率。")
        swap = plan_clip(swap, tokens, device, session)
        bar = ProgressBar(40 * steps)
        stats = dict(lora_targets=len(patches), lora_pairs=sum(map(len, patches.values())))
        with use_loras(patches, stats):
            video, audio = sample(
                root, swap, text, width, height, seconds, fps, steps, seed, device,
                first_frame=first_frame, progress=bar.update_absolute, interrupt=interrupt,
                files=files, session=session, references=ref_latents,
                variants=variants, acceleration=acceleration, metrics=stats,
                **({"advanced":advanced} if advanced is not None else {}),
                **({"shot_plan":shot_plan} if shot_plan is not None else {}),
                **({"step_cache":step_cache} if step_cache is not None else {}),
            )
        cached_all = bool(stats.get("reused_passes")) and stats.get("full_passes")==0
        if patches and not cached_all and not stats["lora_projections"] and any(s for v in patches.values() for _,_,s in v):
            raise RuntimeError("MAGI-2 LoRA 未应用到任何投影。请检查目标层与模型。")
        from .backend.t8_perf import describe
        report = json.dumps({"summary_zh": describe(stats), **stats}, ensure_ascii=False, indent=2)
        from .backend.t8_rate import timing
        info = timing(fps, audio_stats(root), seconds)
        if variants == 1:
            if shot_plan is not None:
                return [(video, audio, *info)], report
            return (video, audio, *info), report
        return [(v, a, *info) for v, a in zip(video, audio)], report


class MAGI2BatchSampler(MAGI2Sampler):
    CATEGORY = "MAGI-2"
    OUTPUT_IS_LIST = (True, False)
    DESCRIPTION = ("多个连续种子共用一次权重扫描，各自独立计算注意力。"
                   "显存需求随批量增加，连接普通 T8 解码节点即可逐条保存。")

    @classmethod
    def INPUT_TYPES(cls):
        spec = super().INPUT_TYPES()
        spec["required"]["variants"] = ("INT", {"default": 4, "min": 2, "max": 12})
        return spec


class MAGI2Shot:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("T8MAGI2_SHOTS",)
    RETURN_NAMES = ("shots",)
    FUNCTION = "append"
    DESCRIPTION = ("每个分镜连接一份独立的文本编码和可选参考潜变量。"
                   "如有参考素材，请把同一组素材用于该分镜的提示词编码和多参编码。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("MAGI2_TEXT",)},
                "optional": {"previous": ("T8MAGI2_SHOTS",), "ref_latents": ("MAGI2_REF_LATENTS",)}}

    def append(self, text, previous=None, ref_latents=None):
        from .backend.t8_sequence import Shots
        shots = Shots() if previous is None else previous
        return (shots.append(text, ref_latents),)


class MAGI2ShotSeeds:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("T8MAGI2_SHOTS",)
    RETURN_NAMES = ("shots",)
    FUNCTION = "assign"
    DESCRIPTION = ("为原始分镜逐条指定种子。先把所有分镜接好，再连接本节点和采样器。"
                   "同镜多档会重复使用同一个种子，按编号重跑会保留原种子。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"shots": ("T8MAGI2_SHOTS",), "seeds": ("STRING", {
            "default": "", "tooltip": "一镜一项，例如 997, -, 23815。- 按原分镜顺序用采样器种子递增。留空恢复全部默认值。"
        })}}

    def assign(self, shots, seeds):
        from .backend.t8_sequence import Shots
        if not isinstance(shots, Shots):
            raise ValueError("请先连接分镜。")
        return (shots.with_seeds(seeds),)


class MAGI2PromptList:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("T8MAGI2_SHOTS",)
    RETURN_NAMES = ("shots",)
    FUNCTION = "encode"
    DESCRIPTION = ("每行一个分镜，共 2–12 行。逐层共用 Qwen 权重，各行分别计算。"
                   "如需共用参考素材，请同时连接参考组和对应的多参编码。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": _choices("text_encoder"),
            "prompts": ("STRING", {"multiline": True, "default": "",
                                   "tooltip": "每个非空行生成一条有声视频。分镜间的注意力独立。"}),
        }, "optional": {"references": ("MAGI2_REFERENCES",),
                        "ref_latents": ("MAGI2_REF_LATENTS",),"vision_cache":("T8MAGI2_VISUAL_CACHE",),
                        "prompt_cache": ("T8MAGI2_PROMPT_CACHE",)}}

    @classmethod
    def VALIDATE_INPUTS(cls, text_encoder=None):
        return _check_paths(text_encoder=text_encoder)

    def encode(self, text_encoder, prompts, references=None, ref_latents=None, vision_cache=None, prompt_cache=None):
        from .backend import t8_prompt_batch
        from .backend.t8_sequence import Shots
        from .backend.text import FEATURE_LAYER
        from .backend.references import validate_reference_latents
        lines = t8_prompt_batch.split_prompts(prompts)
        if (references is None) != (ref_latents is None):
            raise ValueError("请将同一组参考素材的 references 和 ref_latents 一起接入。")
        if references is not None:
            validate_reference_latents(ref_latents)
            expected = (sum(g.kind=="image" for g in references.groups),
                        sum(g.kind=="video" for g in references.groups),
                        sum(g.audio is not None for g in references.groups))
            if expected != tuple(map(len, (ref_latents.images, ref_latents.videos, ref_latents.audios))):
                raise ValueError("分镜参考素材与多参编码的数量或类型不一致。")
            resolver = t8_refs.T8MAGI2ReferencePrompt()
            lines = tuple(resolver.resolve(references, line, True)[0] for line in lines)
        from comfy.utils import ProgressBar
        path = _path("text_encoder", text_encoder)
        device, interrupt = _prepare(5 if references and references.has_visual else 3)
        bar = ProgressBar(FEATURE_LAYER + 1)
        with _stage_time("多行提示词编码"):
            features = t8_prompt_batch.encode(path, lines, device, interrupt, progress=bar.update_absolute,
                                              roots=_text_roots(), references=references,vision_cache=vision_cache,
                                              prompt_cache=prompt_cache)
        shots = Shots()
        for feature in features:
            shots = shots.append(feature, ref_latents)
        return (shots,)


class MAGI2ShotSampler(MAGI2BatchSampler):
    DESCRIPTION = ("2–12 个分镜共用模型、LoRA、尺寸与时长，默认按输入顺序使用连续种子，也可接「指定分镜种子」。"
                   "每个分镜的提示词、参考素材和注意力范围独立。显存占用按所有分镜合计。")

    @classmethod
    def INPUT_TYPES(cls):
        spec = MAGI2Sampler.INPUT_TYPES()
        spec["required"].pop("text")
        spec["required"]["shots"] = ("T8MAGI2_SHOTS",)
        spec["optional"].pop("ref_latents")
        return spec

    def run(self, model, shots, width, height, seconds, fps, steps, seed, first_frame=None,
            acceleration="full"):
        from .backend.t8_sequence import Shots
        if not isinstance(shots, Shots) or not 2 <= len(shots.items) <= 12:
            raise ValueError("请连接多行提示词编码，或串联 2–12 个加入分镜节点。")
        return super().run(model, shots, width, height, seconds, fps, steps, seed,
                           first_frame=first_frame, acceleration=acceleration, variants=len(shots.items))


class MAGI2Decode:
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True, True, True)
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    FUNCTION = "decode"
    DESCRIPTION = "分批解码画面与立体声。多个分镜分阶段复用解码器，三个输出按相同顺序连接到创建视频节点。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("MAGI2_SAMPLES",),
            "video_decoder": _choices("video_decoder"),
            "audio_decoder": _choices("audio_decoder"),
            "tile_size": ("INT", {"default": 512, "min": 0, "max": 2048, "step": 32,
                "tooltip": "Output tile size in pixels. Smaller tiles save VRAM. Zero starts with a full frame. The decoder retries smaller tiles on GPU memory errors."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, video_decoder=None, audio_decoder=None, tile_size=None):
        values = (video_decoder, audio_decoder, tile_size)
        if any(isinstance(v, list) for v in values):
            for row in cls._align(*values):
                ok = cls.VALIDATE_INPUTS(*row)
                if ok is not True:
                    return ok
            return True
        if tile_size is not None and (not isinstance(tile_size, int) or tile_size % 16 or tile_size == 16
                                      or not 0 <= tile_size <= 2048):
            return "Choose 0 for full-frame decoding or a multiple of 16 from 32 to 2048."
        return _check_paths(video_decoder=video_decoder, audio_decoder=audio_decoder)

    @staticmethod
    def _align(*values):
        # Match ComfyUI map-over-list semantics, reusing the last shorter input.
        lists = [v if isinstance(v, list) else [v] for v in values]
        if all(lists):
            for i in range(max(map(len, lists))):
                yield tuple(x[min(i, len(x)-1)] for x in lists)

    def decode(self, samples, video_decoder, audio_decoder, tile_size):
        from comfy.utils import ProgressBar
        from .backend.media import decode_many

        args = (samples, video_decoder, audio_decoder, tile_size)
        jobs = [(latent, _path("video_decoder", v), _path("audio_decoder", a), tile)
                for latent, v, a, tile in self._align(*args)]
        if not jobs:
            return [], [], []
        device, interrupt = _prepare(4)
        bar = ProgressBar(1)
        with _stage_time("音视频解码"):
            result = decode_many(jobs, device, interrupt=interrupt, progress=bar.update_absolute)
        if any(isinstance(value, list) for value in args):
            return result
        return tuple(group[0] for group in result)


class MAGI2NativeLoader:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MODEL","CLIP")
    RETURN_NAMES = ("model","clip")
    FUNCTION = "load"
    DESCRIPTION = ("按需读取 MAGI-2 INT4 或 FITQ 1.35 / 2.25bpw 分片和 Qwen。MODEL 可经原生 LoRA 加载器连接 T8 联合采样。"
                   "CLIP 接原生 CLIP 文本编码，仅支持模型端 LoRA。可选多参用于视觉提示词理解。")

    @classmethod
    def INPUT_TYPES(cls):
        types = MAGI2ModelLoader.INPUT_TYPES()
        # Preserve the saved model name on both sets of example canvases.
        # Prefer installed entries. Missing weights fail exact validation.
        installed = types["required"]["model"][0]
        types["required"]["model"] = (list(dict.fromkeys([*installed, _DEFAULTS["model"], FITQ_NAME])),)
        types["required"]["text_encoder"] = _choices("text_encoder")
        types["optional"].update(MAGI2TextEncode.INPUT_TYPES()["optional"])
        return types

    @classmethod
    def VALIDATE_INPUTS(cls,model=None,text_encoder=None):
        return _check_paths(model=model,text_encoder=text_encoder)

    def load(self,model,text_encoder,swap=None,keep_cache=False,references=None,vision_cache=None,prompt_cache=None):
        from functools import partial
        from .backend.t8_comfy_io import TextEncoder
        _path("text_encoder",text_encoder)
        loaded, = MAGI2ComfyLoader().load(model,swap,keep_cache)
        call=partial(MAGI2TextEncode().encode,vision_cache=vision_cache,prompt_cache=prompt_cache)
        return loaded,TextEncoder(call,text_encoder,references)


class MAGI2NativeSampler(MAGI2Sampler):
    CATEGORY = "MAGI-2"
    DESCRIPTION = ("接 T8 的 MODEL 和原生文本编码输出的 CONDITIONING。"
                   "按 MAGI-2 两套时间表联合采样，读取模型侧 LoRA。")

    @classmethod
    def INPUT_TYPES(cls):
        types = MAGI2Sampler.INPUT_TYPES()
        params = types["required"]
        types["required"] = {"model":("MODEL",),"positive":("CONDITIONING",),
                             **{k:v for k,v in params.items() if k not in ("model","text")}}
        return types

    def run(self,model,positive,width,height,seconds,fps,steps,seed,first_frame=None,
            ref_latents=None,acceleration="full"):
        from .backend.t8_comfy_io import extract
        loaded,_ = MAGI2FromModel().unwrap(model)
        return super().run(loaded,extract(positive),width,height,seconds,fps,steps,seed,
                           first_frame=first_frame,ref_latents=ref_latents,acceleration=acceleration)


class MAGI2NativeBatchSampler(MAGI2BatchSampler):
    DESCRIPTION = ("一份原生文本条件和多参编码生成 2–12 条独立视频。"
                   "所有种子共用 MODEL 及其 LoRA，每个时刻只读取一轮权重。"
                   "长片或多张参考图会增加显存需求，建议先试两个种子。")

    @classmethod
    def INPUT_TYPES(cls):
        spec=MAGI2NativeSampler.INPUT_TYPES()
        spec["required"]["variants"]=("INT",{"default":2,"min":2,"max":12})
        return spec

    def run(self,model,positive,width,height,seconds,fps,steps,seed,variants,
            first_frame=None,ref_latents=None,acceleration="full"):
        from .backend.t8_comfy_io import extract
        loaded,_=MAGI2FromModel().unwrap(model)
        return super().run(loaded,extract(positive),width,height,seconds,fps,steps,seed,
                           first_frame=first_frame,ref_latents=ref_latents,
                           acceleration=acceleration,variants=variants)


class MAGI2NativeShot(MAGI2Shot):
    DESCRIPTION = ("接原生 CLIP 文本编码，或先用条件合并将多条正面条件按次序连接。"
                   "每条条件单独生成一个分镜。同一节点中的条件共享参考潜变量。"
                   "每镜使用不同素材时，请逐镜接入自己的参考编码，并用 previous 串联。")

    @classmethod
    def INPUT_TYPES(cls):
        spec=MAGI2Shot.INPUT_TYPES()
        spec["required"]={"positive":("CONDITIONING",)}
        return spec

    def append(self,positive,previous=None,ref_latents=None):
        from .backend.t8_comfy_io import append_conditions
        return (append_conditions(positive,previous,ref_latents),)


class MAGI2NativeShotSampler(MAGI2ShotSampler):
    DESCRIPTION = ("接加载器的 MODEL，支持原生模型 LoRA。2–12 个分镜共用权重读取，"
                   "保持独立的参考、正面条件和注意力。按分镜顺序输出样本列表。")

    @classmethod
    def INPUT_TYPES(cls):
        spec=MAGI2ShotSampler.INPUT_TYPES()
        required=spec["required"]
        spec["required"]={"model":("MODEL",),"shots":required["shots"],
                          **{k:v for k,v in required.items() if k not in ("model","shots")}}
        return spec

    def run(self,model,shots,width,height,seconds,fps,steps,seed,first_frame=None,acceleration="full"):
        loaded,_=MAGI2FromModel().unwrap(model)
        return super().run(loaded,shots,width,height,seconds,fps,steps,seed,
                           first_frame=first_frame,acceleration=acceleration)


class MAGI2MixedStepSampler(MAGI2NativeShotSampler):
    DESCRIPTION = ("每个分镜按自己的步数完整采样，共享权重读取。per_shot 按输入顺序分配步数，默认使用连续种子。"
                   "compare 让每条提示按同一把种子分别跑完所有档位，先按提示、再按档位输出。"
                   "共用时长、帧率和模型，支持每镜独立尺寸和多参。专家策略需要 full。")

    @classmethod
    def INPUT_TYPES(cls):
        spec = MAGI2NativeShotSampler.INPUT_TYPES()
        fields = spec["required"]
        fields.pop("steps")
        seed = fields.pop("seed")
        fields["layout"] = (["per_shot", "compare"], {"default":"per_shot",
            "tooltip":"per_shot 每镜一个步数。compare 每镜运行每个档位并保持该镜种子一致。"})
        fields["step_counts"] = ("STRING", {"default":"8, 16, 25",
            "tooltip":"用逗号分隔，每条 1–25 步。总输出 2–12 条。比较高步数建议先试 256×144。"})
        fields["seed"] = seed
        spec["optional"].pop("acceleration")
        spec["optional"]["shot_sizes"] = ("STRING", {"default":"",
            "tooltip":"每条提示一个尺寸。留空共用宽高，- 沿用默认值。例如 512x288, -, -。同种子对照的各档位共用该镜的尺寸。"})
        spec["optional"]["selected_outputs"] = ("STRING", {"default":"",
            "tooltip":"留空生成全部。按原始成片编号选择，例如 2 或 2,5,8。从 1 开始，同种子对照按分镜、再按步数排列。只采样选中项，保留原种子。"})
        spec["optional"]["shot_cache_mib"] = ("INT", {"default":0,"min":0,"max":512,
            "tooltip":"可选。给当前节点保留已完成的音视频潜变量，改动一镜时只重算变化的部分。0 关闭并清空。仅限 per_clip、dense、aligned、full。重启或回收节点后清空。"})
        spec["optional"]["shot_profiles"] = ("STRING", {"default":"",
            "tooltip":"留空为完整计算。可填全局策略或按步数顺序填写。compare 下用 16, 16 配 full, time_fidelity，可对照相同种子和步数。分组会预测部分输入，画面和音频可能改变，峰值显存可能增加。"})
        spec["optional"]["reuse_steps"] = ("BOOLEAN", {"default":False,
            "tooltip":"与 shot_cache_mib 共用内存。分次对照不同时间策略时，复用整批输入逐值相同的模型输出。改动顺序、尺寸或部分条件都可能无法命中。设为 0 MiB 时关闭。"})
        return spec

    def run(self, model, shots, width, height, seconds, fps, layout, step_counts, seed, first_frame=None,
            shot_sizes="", selected_outputs="", shot_cache_mib=0, shot_profiles="",reuse_steps=False):
        from .backend.t8_shot_steps import StepPlan
        plan, expanded = StepPlan.build(shots, step_counts, layout, shot_profiles=shot_profiles)
        plan,width,height = plan.spatial(shot_sizes,width,height)
        plan,expanded,width,height = plan.select(expanded,selected_outputs,width,height)
        if plan.sizes and first_frame is not None:
            raise ValueError("不同分辨率不能共用一个首帧。可以给每个分镜单独接入参考素材。")
        loaded, _ = MAGI2FromModel().unwrap(model)
        def render(sub, items, w, h, *, step_cache=None):
            return MAGI2Sampler.run(self, loaded, items, w, h, seconds, fps,
                                    max(sub.steps), seed, first_frame=first_frame,
                                    variants=len(sub.steps), shot_plan=sub,step_cache=step_cache)
        if shot_cache_mib:
            from .backend.t8_shot_cache import ShotCache
            if not hasattr(self,"_shot_cache"):
                self._shot_cache = ShotCache()
            return self._shot_cache.sample(shot_cache_mib,loaded,plan,expanded,width,height,seconds,
                                           fps,seed,first_frame,render,reuse_steps=reuse_steps)
        if hasattr(self,"_shot_cache"):
            self._shot_cache.clear()
        return render(plan,expanded,width,height)


class MAGI2JointGuide:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("GUIDER","LATENT")
    RETURN_NAMES = ("guider","latent_image")
    FUNCTION = "prepare"
    DESCRIPTION = ("将已叠加 LoRA 的 MODEL、正面条件及多参连接到原生 SamplerCustomAdvanced。"
                   "配合 BasicScheduler 的 normal、KSamplerSelect 的 euler。视频与音频使用独立时钟。")

    @classmethod
    def INPUT_TYPES(cls):
        t = MAGI2NativeSampler.INPUT_TYPES()
        return {section:{key:val for key,val in fields.items() if key not in ("seed","steps","acceleration")}
                for section,fields in t.items()}

    def prepare(self,model,positive,width,height,seconds,fps,first_frame=None,ref_latents=None):
        from .backend.t8_advanced import JointGuider, Layout
        from .backend.t8_comfy_io import extract
        loaded,_ = MAGI2FromModel().unwrap(model)
        spec = Layout(width,height,seconds,fps)
        return (JointGuider(model,loaded,extract(positive),spec,first_frame,ref_latents,MAGI2Sampler().run),
                spec.empty())


class MAGI2KSamplerPrepare:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MODEL","CONDITIONING","LATENT")
    RETURN_NAMES = ("model","negative","latent_image")
    FUNCTION = "prepare"
    DESCRIPTION = ("连接自带 KSampler。CFG 为 1，采样器 euler，推荐 normal。"
                   "正面条件接原生文本编码。magi2 由种子生成模型专用双路噪声，comfy 使用 KSampler 原始噪声。")

    @classmethod
    def INPUT_TYPES(cls):
        inputs=MAGI2JointGuide.INPUT_TYPES()
        inputs["required"].pop("positive")
        inputs["required"]["noise_mode"]=(["magi2","comfy"],{"default":"magi2"})
        return inputs

    def prepare(self,model,width,height,seconds,fps,noise_mode="magi2",first_frame=None,ref_latents=None):
        from .backend.t8_ksampler import prepare
        return prepare(model,width,height,seconds,fps,noise_mode,first_frame,ref_latents,
                       MAGI2FromModel().unwrap,MAGI2Sampler().run)


class MAGI2JointNoise:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("NOISE",)
    FUNCTION = "make"
    DESCRIPTION = ("复用 MAGI-2 原有的画面与声音种子规则。可换原生 RandomNoise，但同号种子的噪声会改变。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"seed":MAGI2Sampler.INPUT_TYPES()["required"]["seed"]}}

    def make(self,seed):
        from .backend.t8_advanced import SeparateNoise
        return (SeparateNoise(seed),)


class MAGI2PairedSchedule:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("GUIDER","SIGMAS")
    RETURN_NAMES = ("guider","sigmas")
    FUNCTION = "warp"
    DESCRIPTION = ("接 T8 联合采样准备与原生调度器，两个输出都连接同一个 SamplerCustomAdvanced。"
                   "指数大于 1 时增加低噪声区间的采样密度。比值上限为 0 时用 Euler，"
                   "否则在中间步使用限幅二阶 Adams–Bashforth。改变时间或速度会改变成片。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "guider":("GUIDER",),"sigmas":("SIGMAS",),
            "power":("FLOAT",{"min":.6,"max":2.,"default":1.25,"step":.05,
                              "tooltip":"1 保持原时间表。高于 1 时采样点向后段集中。"}),
            "video_ratio_cap":("FLOAT",{"min":0.,"max":1.5,"default":0.,"step":.05,
                                        "tooltip":"视频步长比上限。0 关闭二阶校正。"}),
            "audio_ratio_cap":("FLOAT",{"min":0.,"max":1.5,"default":1.20,"step":.05,
                                        "tooltip":"音频步长比上限。0 关闭二阶校正。"}),
        }}

    def warp(self,guider,sigmas,power,video_ratio_cap,audio_ratio_cap):
        from .backend.t8_advanced import JointGuider
        if not isinstance(guider,JointGuider):
            raise ValueError("请接入 T8 MAGI-2 联合采样准备的 GUIDER。")
        return guider.reschedule(sigmas,power,video_ratio_cap,audio_ratio_cap)


class MAGI2Refine:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("LATENT", "SIGMAS")
    RETURN_NAMES = ("latent_image", "sigmas")
    FUNCTION = "encode"
    DESCRIPTION = ("将第一阶段的画面放大至目标尺寸，用 Wan 2.2 重新编码，保留原音频潜变量。"
                   "target 接目标尺寸的联合采样准备，sigmas 接 BasicScheduler 的完整时间表。"
                   "两个输出接到同一个 SamplerCustomAdvanced。请保持宽高比，升帧前需外接插帧。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"samples":("MAGI2_SAMPLES",), "images":("IMAGE",),
                            "target":("LATENT",), "sigmas":("SIGMAS",),
                            "vae":_choices("vae"), "tail_steps":("INT",{"default":2,"min":1,"max":99})}}

    @classmethod
    def VALIDATE_INPUTS(cls, vae=None):
        return _check_paths(vae=vae)

    def encode(self, samples, images, target, sigmas, vae, tail_steps):
        from .backend import t8_refine
        from .backend.vae2_2 import load_video_encoder
        prepared = t8_refine.prepare(samples, images, target, sigmas, tail_steps)
        path = _path("vae", vae)
        device, interrupt = _prepare(6)
        interrupt()
        return t8_refine.encode(prepared, load_video_encoder(path, device), interrupt)


class MAGI2JointResult:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_SAMPLES","STRING")
    RETURN_NAMES = ("samples","report")
    FUNCTION = "unpack"
    DESCRIPTION = ("接高级采样器的第一个 LATENT 输出，读取计时与实际的两套时间表。"
                   "请连接与联合采样准备相同的模型，再接 T8 加载双 VAE。")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"latent":("LATENT",)}}

    def unpack(self,model,latent):
        from .backend.t8_advanced import unpack
        from .backend.t8_lora import split_model
        loaded,_ = MAGI2FromModel().unwrap(model)
        root = split_model(loaded)[0]
        return unpack(latent,audio_stats(root))


class MAGI2NativeVAELoader:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("LATENT","VAE","LATENT","VAE","FLOAT")
    RETURN_NAMES = ("video_latent","video_vae","audio_latent","audio_vae","fps")
    FUNCTION = "load"
    DESCRIPTION = ("分离 MAGI-2 音视频潜变量。前两路接原生 VAE 解码，后两路接原生音频 VAE 解码。"
                   "原生音频节点可能降低大音量片段的音量。")

    @classmethod
    def INPUT_TYPES(cls):
        return MAGI2Decode.INPUT_TYPES()

    @classmethod
    def VALIDATE_INPUTS(cls,video_decoder=None,audio_decoder=None,tile_size=None):
        return MAGI2Decode.VALIDATE_INPUTS(video_decoder,audio_decoder,tile_size)

    def load(self,samples,video_decoder,audio_decoder,tile_size):
        from .backend.t8_comfy_io import split
        from .backend.t8_vae_session import DecoderPool
        if not hasattr(self,"_decoder_pool"):
            self._decoder_pool = DecoderPool()
        return split(samples,_path("video_decoder",video_decoder),_path("audio_decoder",audio_decoder),
                     tile_size,_prepare,pool=self._decoder_pool)


_REGISTRY = [
    (MAGI2Status, "下载进度与文件检查"),
    (MAGI2BlockSwap, "显存与预取"),
    (MAGI2ExpertPolicy, "专家路由与读取策略"),
    (MAGI2FITQPrecision, "FITQ 计算精度 · 实验"),
    (MAGI2FitqExperts, "仅替换路由专家 · FITQ 实验"),
    (MAGI2ModelLoader, "加载模型"),
    (MAGI2ComfyLoader, "加载模型 → MODEL"),
    (MAGI2NativeLoader, "加载分片与文本 · MODEL + CLIP"),
    (MAGI2NativeSampler, "联合采样 · MODEL + 正面条件"),
    (MAGI2NativeBatchSampler, "多种子并行采样 · MODEL + 正面条件"),
    (MAGI2NativeShot, "正面条件转独立分镜"),
    (MAGI2NativeShotSampler, "分镜并行采样 · MODEL"),
    (MAGI2MixedStepSampler, "分镜独立步数与同种子对照 · MODEL"),
    (MAGI2NativeVAELoader, "加载双 VAE · 分离音视频"),
    (MAGI2JointGuide, "联合采样准备 · GUIDER + LATENT"),
    (MAGI2KSamplerPrepare, "原生 KSampler 准备 · MODEL + 联合潜变量"),
    (MAGI2JointNoise, "音视频独立噪声 · NOISE"),
    (MAGI2PairedSchedule, "音视频时间校正 · 高级采样"),
    (MAGI2Refine, "分阶段放大 · 重编码与尾段时间表"),
    (MAGI2JointResult, "读取高级采样结果 · LATENT"),
    (MAGI2ToModel, "转为 MODEL"),
    (MAGI2FromModel, "MODEL 转回 · 读取 LoRA"),
    (MAGI2LoRA, "加载 LoRA · 可串联"),
    (MAGI2NativeLoRA, "加载原始 LoRA · MODEL"),
    (MAGI2TextEncode, "提示词与视觉编码"),
    (MAGI2VisualCache, "复用多参视觉特征与音画潜变量"),
    (MAGI2PromptCache, "复用提示词编码 · 分镜"),
    (MAGI2EncodeFrame, "首帧编码"),
    (MAGI2ReferenceImage, "参考图组"),
    (MAGI2ReferenceVideo, "参考视频"),
    (MAGI2ReferenceAudio, "参考音频"),
    (MAGI2RefModLoader, "加载角色参考包 · RefMod"),
    (MAGI2ExportRefMod, "保存角色参考包 · RefMod"),
    (MAGI2EncodeReferences, "多参编码"),
    (MAGI2Sampler, "音视频采样"),
    (MAGI2BatchSampler, "多种子并行采样"),
    (MAGI2Shot, "加入分镜"),
    (MAGI2PromptList, "多行提示词编码 · 分镜"),
    (MAGI2ShotSeeds, "指定分镜种子"),
    (MAGI2ShotSampler, "多提示词分镜采样"),
    (MAGI2Decode, "音视频解码"),
]
for cls, _ in _REGISTRY:
    cls.CATEGORY = "T8/" + cls.CATEGORY.removeprefix("T8/").replace("/loading", "/加载").replace("/conditioning", "/多参")
NODE_CLASS_MAPPINGS = {"T8" + cls.__name__: cls for cls, _ in _REGISTRY}
NODE_DISPLAY_NAME_MAPPINGS = {"T8" + cls.__name__: "T8 MAGI-2 · " + title for cls, title in _REGISTRY}
if __package__:
    from . import t8_refs, t8_video
else:
    import t8_refs
    import t8_video
for module in (t8_refs, t8_video):
    NODE_CLASS_MAPPINGS.update(module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(module.NODE_DISPLAY_NAME_MAPPINGS)
