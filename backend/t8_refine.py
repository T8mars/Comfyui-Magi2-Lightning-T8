"""Re-encode a preview in Wan 2.2 space and run a suffix of a joint clock."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .t8_advanced import clock, layout_of, nested
from .t8_rate import RATES, TRIMMED_RATES, target as target_count, visible


def prepare(samples, images, target, sigmas, tail_steps):
    """Validate the complete request before loading a VAE or copying any frames."""
    layout = layout_of(target)
    vs, aus = layout.shapes()
    video, audio, fps, _, *tail = samples
    if (fps not in RATES or not isinstance(video, torch.Tensor) or video.ndim != 4
            or video.shape[0] != 48 or min(video.shape) < 1
            or not isinstance(audio, torch.Tensor) or not audio.is_floating_point()
            or tuple(audio.shape) != (aus[2], 64)):
        raise ValueError("请连接同一镜头的 MAGI-2 采样结果，保留原片时长。")
    raw = 4 * (vs[2] - 1) + 1
    frames = raw + int(layout.fps == 25.)
    source = 4 * (video.shape[1] - 1) + 1 + int(fps == 25.)
    if fps in TRIMMED_RATES or layout.fps in TRIMMED_RATES:
        if fps != layout.fps or visible(fps, source, tail) != target_count(layout.seconds, fps):
            raise ValueError("16 或 20 fps 细化需要相同的帧率和时长。")
        if isinstance(images, torch.Tensor) and images.ndim == 4 and len(images) == tail[0] < raw:
            images = torch.cat([images, images[-1:].expand(raw-len(images),-1,-1,-1)])
    if layout.fps < fps or frames * fps != source * layout.fps:
        raise ValueError("两次采样实际时长需要相同。支持同帧率或从 12.5 补帧至 25 fps。")
    if (not isinstance(images, torch.Tensor) or images.ndim != 4
            or images.shape[-1] != 3 or min(images.shape) < 1
            or not images.is_floating_point() or len(images) not in (raw, frames)):
        raise ValueError(f"请提供同一镜头的 {raw} 帧 RGB 画面，25 fps 也可以保留末尾重复帧。"
                         "改变帧率前请先用外部插帧节点处理。")
    if not bool(torch.isfinite(audio).all().item()):
        raise ValueError("原片的音频潜变量包含非有限值。")
    grid = clock(sigmas)
    if type(tail_steps) is not int or not 1 <= tail_steps < len(grid) - 1:
        raise ValueError("细化步数必须大于 0 且小于完整时间表步数。")
    return layout, images[:raw], audio, grid[-tail_steps-1:].clone()


def windows(images, layout, interrupt):
    """Bound the extra memory used by resizing to four target frames at once."""
    h, w = layout.height, layout.width
    for i in range(0, len(images), 4):
        if interrupt:
            interrupt()
        part = images[max(0, i-3):i+1].permute(0, 3, 1, 2).float()
        if not bool(torch.isfinite(part).all().item()):
            raise ValueError("输入画面包含非有限数值。")
        if part.shape[-2:] != (h, w):
            part = F.interpolate(part, size=(h, w), mode="bilinear", align_corners=False)
        # Do not modify pixels in the host cache, including equal-size inputs.
        yield part.clamp(0, 1).mul_(2).sub_(1).transpose(0, 1).unsqueeze(0)


@torch.inference_mode()
def encode(prepared, encoder, interrupt):
    layout, images, audio, grid = prepared
    video = encoder.encode_windows(windows(images, layout, interrupt), interrupt=interrupt)
    if not bool(torch.isfinite(video).all().item()):
        raise ValueError("重新编码的画面包含非有限数值。")
    pair = nested(video.float().cpu(), audio.to(dtype=torch.float32, device="cpu", copy=True)[None])
    layout.parts(pair)
    return {"samples":pair, "t8_magi2_layout":layout}, grid
