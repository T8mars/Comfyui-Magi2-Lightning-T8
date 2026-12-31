"""ComfyUI-facing protocol adapters for MAGI-2's Qwen and dual decoders.

The host invokes its own CLIPTextEncode, LoRA loaders, VAEDecode and
VAEDecodeAudio. Keep tokenization paired with MAGI's Qwen template and vision
inputs, which cannot be encoded with a generic CLIP vocabulary.
"""
from __future__ import annotations

import torch

_TAG = 't8_magi2_qwen35'


def conditioning(features):
    if (not isinstance(features,torch.Tensor) or features.ndim != 2 or not len(features)
            or features.shape[-1] != 5120 or not features.is_floating_point()):
        raise ValueError("需要 MAGI-2 的 Qwen3.5-27B 提示词特征。")
    return [[features.unsqueeze(0),{_TAG:1}]]


def extract(value):
    if (not isinstance(value,(tuple,list)) or len(value)!=1 or not isinstance(value[0],(tuple,list))
            or len(value[0])!=2):
        raise ValueError("请选择一个由 T8 MAGI-2 编码的正面条件，不支持合并多个条件。")
    features,metadata = value[0]
    if (not isinstance(metadata,dict) or metadata.get(_TAG)!=1
            or not isinstance(features,torch.Tensor) or not features.is_floating_point()
            or features.ndim!=3 or features.size(0)!=1 or features.size(1)<1 or features.size(2)!=5120):
        raise ValueError("请把 T8 MAGI-2 加载器的 CLIP 接到原生 CLIP 文本编码节点。")
    if set(metadata)!={_TAG}:
        raise ValueError("暂不支持区域、时间段、遮罩或其他附加条件。请直接连接原生 CLIP 文本编码。")
    return features[0].contiguous()


def append_conditions(positive, previous=None, ref_latents=None):
    """Interpret explicit MAGI-2 conditioning entries as *independent* shots.

    Only the dedicated shot node accepts host ConditioningCombine output.
    A normal one-shot sampler must still reject mixed/foreign conditioning.
    """
    from .t8_sequence import Shots
    shots = Shots() if previous is None else previous
    if not isinstance(shots, Shots):
        raise ValueError("请把上一组分镜连接到 previous。")
    if not isinstance(positive,(list,tuple)) or not positive or len(positive)+len(shots.items)>12:
        raise ValueError("请连接原生文本编码或条件合并节点，每组支持 1 到 12 个分镜。")
    for entry in positive:
        shots=shots.append(extract([entry]),ref_latents)
    return shots


class TextEncoder:
    """Lazy, model-only LoRA compatible adapter. Never retains Qwen weights."""
    def __init__(self,encoder,selection,references=None,*,patcher=None):
        self.encoder = encoder
        self.selection = selection
        self.references = references
        if patcher is None:
            from comfy.model_patcher import ModelPatcher
            # The streaming Qwen encoder exposes no text-side LoRA keys.
            cpu = torch.device("cpu")
            patcher = ModelPatcher(torch.nn.Module(),cpu,cpu)
        self.patcher = patcher
        self.cond_stage_model = patcher.model

    def clone(self):
        return TextEncoder(self.encoder,self.selection,self.references,patcher=self.patcher.clone())

    def add_patches(self,patches,strength_patch=1.0,strength_model=1.0):
        if strength_model!=1.0 or (strength_patch and any(
                not isinstance(k,str) or not k.startswith('diffusion_model.') for k in patches)):
            raise ValueError("T8 暂不支持 Qwen 文本端 LoRA。请使用模型侧 LoRA。")
        # Host passes the same patch dictionary to the MODEL and CLIP sides.
        return []

    def tokenize(self,text):
        if not isinstance(text,str):
            raise TypeError("MAGI-2 提示词必须是文本。")
        # Delay tokenization until the Qwen tokenizer and vision processor
        # are available. The original, unmodified prompt is the input here.
        return {_TAG:text}

    def encode_from_tokens_scheduled(self,tokens):
        if not isinstance(tokens,dict) or set(tokens)!={_TAG} or not isinstance(tokens[_TAG],str):
            raise ValueError("无法使用其他模型的分词结果。")
        result, = self.encoder(self.selection,tokens[_TAG],self.references)
        return conditioning(result)


class VideoVAE:
    """ComfyUI VAEDecode passes a single BCTHW video tensor."""
    latent_channels = 48
    def __init__(self,path,fps,frames,tile,prepare,*,visible=None):
        self.visible = frames if visible is None else visible
        self.path,self.fps,self.frames,self.tile,self.prepare = path,fps,frames,tile,prepare

    @torch.inference_mode()
    def decode(self,samples):
        from .media import decode_video
        if (samples.ndim!=5 or tuple(samples.shape[:2])!=(1,48) or min(samples.shape)<1
                or 4*(samples.shape[2]-1)+1+int(self.fps==25)!=self.frames):
            raise ValueError("请将 MAGI-2 视频 LATENT 连接到同一分镜的视频 VAE。")
        device,interrupt = self.prepare(4)
        from .t8_vae_session import borrow
        with borrow(self, device, interrupt) as options:
            pixels = decode_video(self.path,samples[0],self.fps,device,tile_size=self.tile,
                                  interrupt=interrupt,**options)
        if len(pixels)!=self.frames:
            raise ValueError("MAGI-2 画面帧数与采样不符。")
        return pixels[:self.visible].unsqueeze(0)


class AudioVAE:
    """ComfyUI VAEDecodeAudio receives BCT latents and expects samples last."""
    latent_channels = 64
    audio_sample_rate_output = 44100
    audio_sample_rate = 44100
    def __init__(self,path,stats,n,length,prepare):
        self.path,self.stats,self.n,self.length,self.prepare = path,stats,n,length,prepare

    @torch.inference_mode()
    def decode(self,samples):
        from .media import decode_audio
        if tuple(samples.shape)!=(1,64,self.n):
            raise ValueError("请将 MAGI-2 音频 LATENT 连接到同一分镜的音频 VAE。")
        device,interrupt = self.prepare(4)
        from .t8_vae_session import borrow
        with borrow(self, device, interrupt) as options:
            clip = decode_audio(self.path,self.stats,samples[0].T.contiguous(),device,interrupt=interrupt,**options)
        signal = clip['waveform']
        if (clip['sample_rate']!=44100 or signal.ndim!=3 or tuple(signal.shape[:2])!=(1,2)
                or signal.shape[-1]<1):
            raise ValueError("MAGI-2 解码器需要 44.1 kHz 立体声。")
        # Match the original clip trim. The host may also normalize loud
        # content. Return a writable, non-inference tensor for that operation.
        with torch.inference_mode(False):
            return signal[...,:self.length].transpose(1,2).clone(memory_format=torch.contiguous_format)


def split(samples,video_path,audio_path,tile_size,prepare,*,pool=None):
    from .t8_rate import RATES, visible
    video,audio,fps,stats,*extra = samples
    if (fps not in RATES or video.ndim!=4 or video.shape[0]!=48 or audio.ndim!=2
            or audio.shape[1]!=64 or min(*video.shape,*audio.shape)<1):
        raise ValueError("需要配对的 MAGI-2 音视频采样结果。")
    frames = 1+4*(video.shape[1]-1)+int(fps==25)
    count = visible(fps,frames,extra)
    length = round(count*44100/fps)
    v = VideoVAE(video_path,fps,frames,tile_size,prepare,visible=count)
    a = AudioVAE(audio_path,stats,len(audio),length,prepare)
    if pool is not None:
        pool.attach("video",v)
        pool.attach("audio",a)
    return ({"samples":video.unsqueeze(0)},v,
            {"samples":audio.T.contiguous().unsqueeze(0),"sample_rate":44100,"type":"audio"},a,float(fps))
