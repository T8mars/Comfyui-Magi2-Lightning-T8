"""MAGI-2 projection LoRAs, kept separate from the original quantized weights."""
from __future__ import annotations
from functools import lru_cache
import json
import math
from pathlib import Path
from types import MappingProxyType

import torch
from safetensors import safe_open


@lru_cache(1)
def shapes():
    """Unpacked rows (all modalities), input width, number of row groups."""
    config = json.loads(Path(__file__).with_name("magi2.json").read_text(encoding="utf8"))["arch_config"]
    h = config["hidden_size"]
    q = config["num_heads_q"] * config["head_dim"]
    kv = config["num_heads_kv"] * config["head_dim"]
    moe = config["moe_config"]
    result = {}
    for i in range(config["num_layers"]):
        n = 3 if i in config["mm_layers"] else 1
        def put(name, out, width, groups=1):
            result[f"block.layers.{i}.{name}.weight"] = out * groups, width, groups
        put("attention.linear_qkv", q + kv * 2, h, n)
        put("attention.linear_proj", h, q, n)
        if i in moe["moe_layers"]:
            split = moe["split_merge_intermediate_size"]
            put("mlp.split_linear", split, h)
            put("mlp.merge_linear", h, split)
            for name, field, groups in (("shared", "shared_expert", 1), ("modality", "modality_specific_expert", 3)):
                inter = moe[field + "_intermediate_size"]
                put(f"mlp.{name}_gate_up_proj", inter * 2, h, groups)
                put(f"mlp.{name}_down_proj", h, inter, groups)
        else:
            put("mlp.gate_up_proj", 2 * config["intermediate_size"], h, n)
            put("mlp.down_proj", h, config["intermediate_size"], n)
    return MappingProxyType(result)


def validate(key, A, B, strength, alpha=None):
    if key not in shapes():
        raise ValueError(f"Unsupported MAGI-2 LoRA target {key}")
    out, width, groups = shapes()[key]
    if any(not isinstance(x, torch.Tensor) or x.dtype not in (torch.float16,torch.float32,torch.bfloat16)
           or x.layout != torch.strided or x.device.type == "meta" for x in (A, B)):
        raise ValueError(f"Expected FP16/BF16/FP32 LoRA tensors at {key}")
    if A.ndim not in (2, 3) or A.ndim != B.ndim:
        raise ValueError(f"Expected paired LoRA matrices at {key}")
    rank = A.shape[-2]
    expected = ((rank, width), (out, rank)) if A.ndim == 2 else (
        (groups, rank, width), (groups, out // groups, rank))
    if rank == 0 or (A.shape, B.shape) != expected:
        raise ValueError(f"{key} needs shapes {expected}, got {tuple(A.shape)}, {tuple(B.shape)}")
    scale = float(strength) * (1. if alpha is None else float(alpha) / rank)
    if not math.isfinite(scale):
        raise ValueError(f"Nonfinite LoRA scale at {key}")
    A, B = A.detach().cpu().contiguous(), B.detach().cpu().contiguous()
    if not all(torch.isfinite(t).all().item() for t in (A, B)):
        raise ValueError(f"Nonfinite MAGI-2 LoRA at {key}")
    return A, B, scale


def combine(*layers):
    out = {}
    for layer in layers:
        for k, values in layer.items():
            out[k] = out.get(k, ()) + tuple(values)
    return out


@lru_cache(1)
def _names():
    names = {}
    for key in shapes():
        short = key.removesuffix(".weight")
        for prefix in ("", "diffusion_model.", "model.diffusion_model.", "transformer.",
                       "base_model.model.", "base_model.model.transformer.", "model."):
            for alias in (short, short.replace(".attention.", ".attn.")):
                names[prefix+alias] = (key, None)
                if shapes()[key][2] == 1:
                    names[prefix+alias+".proj"] = (key, None)
                else:
                    for group in range(3):
                        names[prefix+alias+f".proj_{group}"] = (key, group)
        names["lora_unet_"+short.replace(".", "_")] = (key, None)
    return names


_PARTS = {".alpha":"alpha"}
for _down, _up in (("lora_A", "lora_B"), ("lora_down", "lora_up"), ("lora.down", "lora.up")):
    for _suffix in ("", ".weight", ".default.weight"):
        _PARTS["."+_down+_suffix] = "A"
        _PARTS["."+_up+_suffix] = "B"


def _modal_pair(key, pieces, strength):
    """Pack LatentFlow's separate video/audio/text branches. Unspecified branches remain zero."""
    rows, width, count = shapes()[key]
    rows //= count
    ranks = []
    for n, (a,b,alpha) in pieces.items():
        if (a.ndim != 2 or a.shape[1] != width or not a.shape[0] or b.shape != (rows,a.shape[0])
                or not a.is_floating_point() or not b.is_floating_point()):
            raise ValueError(f"Invalid MAGI-2 modality {n} for {key}")
        ranks.append(a.shape[0])
    rank = max(ranks)
    dtype = next(iter(pieces.values()))[0].dtype
    A = torch.zeros((count,rank,width), dtype=dtype)
    B = torch.zeros((count,rows,rank), dtype=torch.float32)
    for n, (a,b,alpha) in pieces.items():
        r = a.shape[0]
        A[n,:r].copy_(a)
        B[n,:,:r].copy_(b).mul_(float(alpha)/r if alpha is not None else 1.)
    return validate(key, A, B, strength)


def read(path, strength=1., strict=True):
    """Load only dense projection adapters. Reject mismatched ranks and unsupported families."""
    path = Path(path)
    if path.suffix.lower() != ".safetensors":
        raise ValueError("MAGI-2 LoRA requires a .safetensors file")
    from . import t8_dmd
    # The author reused the g0042 filename. The revised 288 tensors are
    # byte-identical to the original interior layers. Never filter by name.
    correct_legacy = t8_dmd.is_original(path)
    removed = 0
    groups, unsupported, result = {}, [], {}
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        for name in f.keys():
            if correct_legacy and name.startswith(t8_dmd.EDGE_PREFIXES):
                removed += 1
                continue
            for suffix, part in _PARTS.items():
                if not name.endswith(suffix):
                    continue
                key = _names().get(name[:-len(suffix)])
                if not key:
                    break
                group = groups.setdefault(key, {})
                if part in group:
                    raise ValueError(f"Duplicate {part} at {key}")
                group[part] = name
                break
            else:
                key = None
            if not key:
                unsupported.append(name)
        if not groups or (strict and unsupported):
            raise ValueError(f"Unrecognized MAGI-2 LoRA keys in {path.name}: {unsupported[:4]}. "
                             "Use a MAGI-2 482B adapter with matched projection names.")
        split = {}
        for (key, modality), names in groups.items():
            if "A" not in names or "B" not in names:
                raise ValueError(f"Missing paired LoRA A/B for {key}")
            a, b = f.get_tensor(names["A"]), f.get_tensor(names["B"])
            alpha = f.get_tensor(names["alpha"]).item() if "alpha" in names else meta.get("lora_alpha")
            if modality is None:
                result[key] = (validate(key, a, b, strength, alpha),)
            else:
                split.setdefault(key, {})[modality] = (a,b,alpha)
        for key, pieces in split.items():
            if key in result:
                raise ValueError(f"Conflicting full and per-modality adapters at {key}")
            result[key] = (_modal_pair(key, pieces, strength),)
    extra = {}
    if correct_legacy:
        if removed != 32 or len(result) != 144:
            raise ValueError("The original DMD2 adapter changed while it was being loaded")
        extra.update(dmd2_legacy_g0042=True, excluded_layers=list(t8_dmd.EDGE_LAYERS),
                     excluded_tensors=removed)
    return result, dict(file=path.name, strength=strength, targets=len(result), **extra,
                        layers=len({key.split(".")[2] for key in result}),
                        ranks=sorted({v[0][0].shape[-2] for v in result.values()}),
                        ignored=len(unsupported), ignored_examples=unsupported[:6])


def split_model(model):
    if not isinstance(model, (list, tuple)) or not 3 <= len(model) <= 5 or not hasattr(model[1], "int4_kernel"):
        raise ValueError("请连接 T8 MAGI-2 模型加载器。")
    return (*model[:3], model[3] if len(model)>3 else None, model[4] if len(model)>4 else {})


def with_patches(model, patches):
    root, swap, files, session, existing = split_model(model)
    return root, swap, files, session, combine(existing, patches)
