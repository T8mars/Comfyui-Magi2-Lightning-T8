"""Interpolate decoded frames to any frame rate. No CUDA or model I/O on import."""
from __future__ import annotations


def frame_plan(frames, source_fps, target_fps):
    """Return (left source frame, position between it and the next) for each output frame."""
    plan = []
    for index in range(max(2, round(frames * target_fps / source_fps))):
        position = min(index * source_fps / target_fps, frames - 1)
        left = min(int(position), frames - 2)
        plan.append((left, position - left))
    return plan


class T8InterpolateToFPS:
    """ComfyUI's own interpolation node only multiplies by whole numbers, so 12.5 fps cannot reach 16."""

    CATEGORY = "T8/MAGI-2"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    DESCRIPTION = (
        "把视频插帧到指定帧率，可以不是整数倍，例如 12.5 到 16。时长不变，音频直接沿用。"
        "插帧模型用 ComfyUI 自带的 Load Frame Interpolation Model 加载，支持 RIFE 和 FILM。"
        "原视频已达到目标帧率时画面原样通过，fps 输出为实际帧率。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        rate = {"min": 1.0, "max": 240.0, "step": 0.01}
        return {"required": {
            "interp_model": ("INTERP_MODEL",),
            "images": ("IMAGE",),
            "source_fps": ("FLOAT", {"default": 12.5, **rate, "tooltip": "原视频的帧率，和采样节点的帧率保持一致。"}),
            "target_fps": ("FLOAT", {"default": 16.0, **rate, "tooltip": "想要的帧率。原视频已经达到或超过时，画面原样通过。"}),
        }}

    def run(self, interp_model, images, source_fps, target_fps):
        frames, height, width, channels = images.shape
        if frames < 2 or target_fps <= source_fps * 1.001:
            return images, float(source_fps)

        import torch
        import comfy.model_management as mm
        import comfy.utils
        from comfy.ldm.common_dit import pad_to_patch_size

        plan = frame_plan(frames, source_fps, target_fps)
        device, dtype = interp_model.load_device, interp_model.model_dtype()
        net = interp_model.model
        mm.load_models_gpu([interp_model], memory_required=net.memory_used_forward(images.shape, dtype))
        align = getattr(net, "pad_align", 1)

        def load(index):
            frame = images[index:index + 1].movedim(-1, 1).to(device=device, dtype=dtype)
            if align > 1:
                frame = pad_to_patch_size(frame, (align, align), padding_mode="reflect")
            return frame, net.extract_features(frame)

        output = torch.empty((len(plan), height, width, channels), dtype=images.dtype, device=mm.intermediate_device())
        progress, loaded = comfy.utils.ProgressBar(len(plan)), {}
        with torch.inference_mode():
            for index, (left, position) in enumerate(plan):
                if position < 0.02 or position > 0.98:
                    output[index] = images[left + (position > 0.5)]
                else:
                    # Neighbouring output frames share source frames. Keep features for the current pair only.
                    loaded = {key: value for key, value in loaded.items() if key >= left}
                    for key in (left, left + 1):
                        if key not in loaded:
                            loaded[key] = load(key)
                    (first, first_features), (second, second_features) = loaded[left], loaded[left + 1]
                    timestep = torch.full((1, 1, *first.shape[2:]), position, device=device, dtype=dtype)
                    middle = net(first, second, timestep=timestep,
                                 cache={"img0": first_features, "img1": second_features})
                    output[index] = middle[0, :, :height, :width].movedim(0, -1).to(output).clamp(0.0, 1.0)
                progress.update(1)
        return output, float(target_fps)


NODE_CLASS_MAPPINGS = {"T8InterpolateToFPS": T8InterpolateToFPS}
NODE_DISPLAY_NAME_MAPPINGS = {"T8InterpolateToFPS": "T8 MAGI-2 · 插帧到指定帧率"}
