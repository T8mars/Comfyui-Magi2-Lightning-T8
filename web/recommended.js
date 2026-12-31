// The recommended templates are in Chinese even on an English ComfyUI desktop.
// Only change display labels. Widget keys, values and all socket types stay intact.
import { app } from "../../scripts/app.js";

const labels = Object.freeze({
  "swap": "内存设置",
  "experts_per_batch": "每批专家数",
  "token_chunk": "每块词元数",
  "prefetch": "预取权重",
  "fast_grouped_mm": "分组矩阵加速",
  "ram_cache_gb": "内存缓存上限（GiB）",
  "vram_cache_gb": "显存缓存上限（GiB）",
  "int4_kernel": "计算内核（仅 INT4）",
  "attention": "注意力算法",
  "io_profile": "读取方式",
  "expert_policy": "专家路由",
  "io_window": "读取窗口",
  "ram_policy": "缓存策略",
  "projection_policy": "投影方式",
  "dense": "稠密层精度",
  "experts": "专家层精度",
  "qk_rope": "归一化与旋转编码",
  "window": "生效步段",
  "references": "参考素材",
  "vision_cache": "视觉缓存",
  "prompt_cache": "提示词缓存",
  "model": "模型",
  "clip": "文本编码器",
  "text_encoder": "文本编码器",
  "keep_cache": "保留缓存",
  "CONDITIONING": "提示条件",
  "text": "提示词",
  "positive": "正面条件",
  "first_frame": "首帧图像",
  "ref_latents": "参考特征",
  "samples": "采样结果",
  "report": "运行报告",
  "width": "宽度",
  "height": "高度",
  "seconds": "时长（秒）",
  "fps": "帧率",
  "steps": "采样步数",
  "seed": "随机种子",
  "control_after_generate": "生成后更新种子",
  "acceleration": "采样方式",
  "source": "输入内容",
  "STRING": "文本",
  "video_latent": "视频特征",
  "video_vae": "视频解码器",
  "audio_latent": "音频特征",
  "audio_vae": "音频解码器",
  "video_decoder": "视频解码器",
  "audio_decoder": "音频解码器",
  "tile_size": "分块尺寸",
  "vae": "编解码器",
  "IMAGE": "图像",
  "AUDIO": "音频",
  "images": "图像序列",
  "audio": "音频",
  "VIDEO": "视频",
  "bit_depth": "色彩位深",
  "color_space": "色彩空间",
  "chroma_subsampling": "色度采样",
  "codec": "编码器",
  "video": "视频",
  "filename_prefix": "文件名前缀",
  "format": "封装格式",
  "MASK": "遮罩",
  "image": "选择图片",
  "upload": "上传图片",
  "order": "素材顺序",
  "include_video_audio": "保留视频原声",
  "prompt": "提示词",
  "strict": "严格检查",
  "preview": "参考预览",
  "image_budget": "图像分辨率",
  "lora_name": "选择微调模型",
  "strength": "微调强度",
  "negative": "负面条件",
  "latent_image": "初始特征",
  "noise_mode": "噪声方式",
  "LATENT": "采样特征",
  "cfg": "引导强度",
  "sampler_name": "采样算法",
  "scheduler": "调度方式",
  "denoise": "降噪强度",
  "latent": "采样特征",
  "shots": "分镜列表",
  "prompts": "分镜提示词",
  "layout": "排列方式",
  "step_counts": "对照步数",
  "shot_sizes": "分镜尺寸",
  "selected_outputs": "输出编号",
  "shot_cache_mib": "分镜缓存（MiB）",
  "shot_profiles": "分镜设置",
  "reuse_steps": "复用采样步骤",
  "preview_text": "预览内容",
  "preview_mode": "显示方式",
  "format.codec": "视频编码",
  "choose file to upload": "上传图片",
  "choose file to input": "选择图片",
  "choose image to upload": "上传图片",
  "image_1": "图片 1",
  "image_2": "图片 2",
  "image_3": "图片 3",
  "image_4": "图片 4",
  "image_5": "图片 5",
  "image_6": "图片 6",
  "video_1": "视频 1",
  "video_2": "视频 2",
  "track_1": "视频原声 1",
  "track_2": "视频原声 2",
  "audio_1": "音频 1",
  "audio_2": "音频 2"
});

function labelTemplate(node) {
  if (node?.properties?.t8_workflow_zh !== 1) return;
  for (const widget of node.widgets ?? []) {
    if (!Object.hasOwn(labels, widget.name)) continue;
    widget.label = labels[widget.name];
    if (widget.type === "toggle") {
      const preview = widget.name === "preview_mode";
      widget.options = { ...widget.options,
        on: preview ? "排版文本" : "开启",
        off: preview ? "纯文本" : "关闭",
      };
    }
  }
  for (const ports of [node.inputs, node.outputs]) {
    for (const port of ports ?? []) {
      if (Object.hasOwn(labels, port.name)) port.label = labels[port.name];
    }
  }
}

app.registerExtension({
  name: "T8.MAGI2.Recommended.Chinese",
  loadedGraphNode: labelTemplate,
  afterConfigureGraph() {
    for (const node of app.graph?._nodes ?? []) labelTemplate(node);
  },
});
