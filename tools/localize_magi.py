"""Convert a standalone ComfyUI MAGI-2 partner request into an offline T8 graph.

Only imports data from a few allowlisted source nodes. Does not load a checkpoint,
contact an endpoint, upload media, queue a task or copy unrelated graph fields.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path,PureWindowsPath
import re

if __package__:
    from ._workflow_cases import Graph
else:
    from _workflow_cases import Graph


# Keep the converter standalone, including when run outside the ComfyUI installation.
FPS_CHOICES = (12.5, 16., 20., 25.)
TYPES={"Magi2TextToVideoApi":"text","Magi2ImageToVideoApi":"frame","Magi2ReferenceToVideoApi":"refs"}
SOURCES={"image":("LoadImage","image"),"video":("LoadVideo","file"),"audio":("LoadAudio","audio")}
MEDIA={"image":10,"video":5,"audio":5}
RATIOS={"16:9":16/9,"9:16":9/16,"1:1":1.,"4:3":4/3,"3:4":3/4,"21:9":21/9}
FIELDS=("prompt","duration","aspect_ratio","resolution","generate_audio","seed")
MODELS={"int4":"MAGI-2-INT4-ConvRot","fitq":"MAGI-2-FITQ/2.25bpw"}


def _canvas(data):
    """Read linked source ports and the six explicit partner widgets."""
    links={}
    for row in data.get("links",[]):
        if isinstance(row,list) and len(row)>=5:
            index,a,k,b,j=row[:5]
        elif isinstance(row,dict):
            index,a,k,b,j=(row[n]for n in ("id","origin_id","origin_slot","target_id","target_slot"))
        else:
            raise ValueError("Unsupported canvas links. Export ComfyUI API JSON.")
        if index in links:raise ValueError("Duplicate graph link")
        links[index]=(str(a),k,str(b),j)
    out={}
    allowed={kind:key for kind,key in SOURCES.values()}
    for n in data["nodes"]:
        k=n["type"]
        if k not in TYPES and k not in allowed:continue
        uid=str(n["id"])
        if uid in out:raise ValueError("Duplicate canvas node")
        named=n.get("widgets_values_named") or {}
        values=n.get("widgets_values",[])
        if k in TYPES:
            if all(f in named for f in FIELDS):
                args={f:named[f] for f in FIELDS}
            elif isinstance(values,list) and (len(values)==6 or (len(values)==7 and
                    values[6] in ("fixed","randomize","increment","decrement"))):
                args=dict(zip(FIELDS,values[:6]))
            else:
                raise ValueError("Export the workflow in ComfyUI API format to resolve the MAGI-2 widgets")
        else:
            field=allowed[k]
            args={field:(named[field] if field in named else values[0] if values else None)}
        for j,port in enumerate(n.get("inputs",[])):
            edge=port.get("link")
            if edge is None:continue
            a,index,b,pos=links[edge]
            if b!=uid or pos!=j:raise ValueError("Canvas link points to the wrong port")
            args[port["name"]]=[a,index]
        out[uid]={"class_type":k,"inputs":args}
    return out


def _media_value(graph,connection,kind):
    cls,key=SOURCES[kind]
    if not isinstance(connection,list) or len(connection)!=2 or connection[1]!=0:
        raise ValueError(f"Connect {cls} directly to the MAGI-2 {kind} input")
    root=graph.get(str(connection[0]),{})
    if root.get("class_type")!=cls:
        raise ValueError(f"Expected a direct local {cls} input. Reconnect custom loaders manually.")
    path=root["inputs"].get(key)
    if (not isinstance(path,str) or not path.strip() or ":" in path or "\x00" in path
            or PureWindowsPath(path).anchor or ".." in PureWindowsPath(path).parts
            or re.search(r"\[(?:output|temp)\]\s*$",path,re.I)):
        raise ValueError(f"{cls} must refer to a named local input file")
    return path


def _connections(inputs):
    seen={}
    def add(kind,key,value):
        if not re.fullmatch(kind+r"_[1-9]\d?",key) or int(key.split("_")[1])>MEDIA[kind]:
            raise ValueError(f"Unknown {kind} port {key}")
        if key in seen:raise ValueError(f"Duplicate input {key}")
        if value is not None:seen[key]=value
    for key,value in inputs.items():
        if key in FIELDS or key.startswith(("auth_token","api_key","unique_id")):continue
        for kind,count in MEDIA.items():
            group=f"reference_{kind}s"
            if key==group:
                if not isinstance(value,dict):raise ValueError("Expected a dictionary of named media inputs")
                for k,v in value.items():add(kind,k,v)
                break
            if key.startswith((kind+"_",group+".")):
                add(kind,key.removeprefix(group+"."),value)
                break
        else:
            raise ValueError(f"Unsupported MAGI-2 reference field {key}")
    if not seen:raise ValueError("No connected reference media")
    return {f"{k}_{i}":seen[f"{k}_{i}"]for k,n in MEDIA.items() for i in range(1,n+1)if f"{k}_{i}" in seen}


def _dimensions(ratio,size):
    if size:
        m=re.fullmatch(r"(\d+)[xX×](\d+)",size)
        if not m:raise ValueError("Use WIDTHxHEIGHT, for example 848x480")
        w,h=map(int,m.groups())
    elif ratio in RATIOS:
        r=RATIOS[ratio]
        w,h=(1920,1080)if r==16/9 else (1080,1920)if r==9/16 else (
            (1080*r,1080) if r>=1 else (1080,1080/r))
        w,h=round(w/16)*16,round(h/16)*16
    else:
        raise ValueError("For a source set to auto choose its local frame size using --size WIDTHxHEIGHT")
    if min(w,h)<64 or max(w,h)>2048 or w%16 or h%16:
        raise ValueError("Select --size with both dimensions multiples of 16, 64 to 2048")
    return w,h


def parse(data,*,uid=None,size=None):
    if not isinstance(data,dict):raise ValueError("Expected a ComfyUI graph")
    if isinstance(data.get("nodes"),list):
        graph=_canvas(data)
    elif isinstance(data.get("prompt"),dict) and "class_type"not in data["prompt"]:
        graph=data["prompt"]
    else:
        graph=data
    choices=[k for k,n in graph.items() if isinstance(n,dict) and n.get("class_type") in TYPES
             and (uid is None or str(k)==str(uid))]
    if len(choices)!=1:raise ValueError("Select one MAGI-2 partner node with --node ID")
    node=graph[choices[0]]
    mode=TYPES[node["class_type"]]
    x=node["inputs"]
    if any(k not in x for k in FIELDS) or not isinstance(x["prompt"],str) or not x["prompt"].strip():
        raise ValueError("Use a text prompt and literal MAGI-2 settings")
    if (type(x["seed"])is not int or not 0<=x["seed"]<2**32 or
            type(x["duration"])is not int or not 4<=x["duration"]<=30 or
            type(x["generate_audio"]) is not bool or x["resolution"]!="1080p" or
            x["aspect_ratio"] not in (*RATIOS,"auto")):
        raise ValueError("Unsupported or linked settings in partner node")
    w,h=_dimensions(x["aspect_ratio"],size)
    if x.get("last_frame") is not None:
        raise ValueError("The local MAGI-2 sampler supports first-frame conditioning only. Keep the source workflow with last_frame.")
    if mode=="refs":
        media={k:_media_value(graph,v,k.split("_")[0]) for k,v in _connections(x).items()}
    elif mode=="frame":
        media={"image_1":_media_value(graph,x.get("first_frame"),"image")}
    else:
        media={}
    if mode!="refs":
        extras=[k for k in x if k not in FIELDS and k not in ("first_frame","last_frame")
                and not k.startswith(("auth_token","api_key","unique_id"))]
        if extras:raise ValueError(f"Unsupported partner fields {extras}")
    return dict(mode=mode,prompt=x["prompt"],width=w,height=h,seconds=x["duration"],seed=x["seed"],
                sound=x["generate_audio"],media=media,source_id=choices[0])


def build(data,*,uid=None,size=None,model="int4",steps=8,fps=12.5):
    if model not in MODELS or type(steps)is not int or not 1<=steps<=100 or fps not in FPS_CHOICES:
        raise ValueError("Invalid T8 checkpoint, steps or fps")
    values=parse(data,uid=uid,size=size)
    w,h=values["width"],values["height"]
    ref=values["mode"]=="refs"
    image=values["mode"]=="frame"
    g=Graph()
    media={}
    for i,(port,name) in enumerate(values["media"].items()):
        key,slot=port.split("_")
        kind,field=SOURCES[key]
        col,line=divmod(i,3)
        if not line:g.group(f"本地素材  {col+1}",380*col,355,1260,"source")
        params={field:name}
        if key=="image":params["upload"]="image"
        g.add(100+i,kind,{"image":"图片","video":"视频","audio":"音频"}[key]+" "+slot,
              (25+380*col,100+386*line,305,306),"source",**params)
        media[port]=(100+i,0)
    x=380*math.ceil(len(media)/3)
    if ref:
        g.group("多参输入与编号",x,445,1260,"prompt")
        g.add(11,"T8MAGI2ReferenceInputs","多参素材 · 保留原提示词编号",(x+25,100,395,790),
              "prompt",media,prompt=values["prompt"],include_video_audio=True)
        g.add(12,"PreviewAny","核对本地编号",(x+25,961,395,245),"prompt",{"source":(11,2)})
        x+=470
    for i,(title,color) in enumerate((("分片与内存","model"),("条件与 LoRA","prompt"),
                                      ("原生接口采样","sample"),("画面与声音","output"),("本地保存","output"))):
        g.group(title,x+460*i,435,1260,color)
    x+=25
    y,z,out,save=(x+i*460 for i in range(1,5))
    g.add(1,"T8MAGI2BlockSwap","显存与预取",(x,100,385,300),"model",
          experts_per_batch=0,token_chunk=0,prefetch=True,fast_grouped_mm=True,
          ram_cache_gb=-1,vram_cache_gb=-1,int4_kernel="auto",
          attention="sage_fine",io_profile="windows_nvme")
    g.add(27,"T8MAGI2ExpertPolicy","全量路由 · 固定投影",(x,480,385,172),"model",{"swap":(1,0)},
          expert_policy="full",io_window="wide256",ram_policy="hot_rows",projection_policy="per_clip")
    loader={"swap":(27,0)}
    tokens={"clip":(2,1)}
    joint={"model":(22,0),"positive":(3,0)}
    if ref:
        g.add(30,"T8MAGI2VisualCache","复用已编码参考图和视频",(x,730,385,138),"model",
              capacity_mib=128,revision=0)
        loader.update(references=(11,0),vision_cache=(30,0))
        tokens.update(text=(11,1))
        joint.update(ref_latents=(19,0))
    g.add(2,"T8MAGI2NativeLoader","本地加载 MAGI-2 与 Qwen",(x,941,385,216),"model",loader,
          model=MODELS[model],text_encoder="auto",keep_cache=False)
    g.add(3,"CLIPTextEncode","原生文本编码 · Qwen3.5",(y,100,385,359),"prompt",tokens,
          text="" if ref else values["prompt"])
    if ref:
        g.add(19,"T8MAGI2EncodeReferences","参考组与提示词顺序一致",(y,529,385,165),"model",
              {"references":(11,0)},vae="Wan2.2_VAE.pth",audio_decoder="ear_vae.pyt",image_budget="original")
    if image:
        g.add(18,"T8MAGI2EncodeFrame","首帧与输出尺寸对齐",(y,529,385,165),"model",
              {"image":media["image_1"]},vae="Wan2.2_VAE.pth",width=w,height=h)
        joint.update(first_frame=(18,0))
    g.add(22,"T8MAGI2NativeLoRA","原始 LoRA · 默认关闭",(y,780,385,217),"model",
          {"model":(2,0)},lora_name="（未选择）",strength=0.,strict=True)
    g.add(23,"PreviewAny","查看 LoRA 匹配",(y,1070,385,139),"model",{"source":(22,1)})
    g.add(4,"T8MAGI2NativeSampler",f"音视频联合采样 · {steps} 步",(z,100,385,439),"sample",joint,
          width=w,height=h,seconds=float(values["seconds"]),fps=float(fps),steps=steps,seed=values["seed"],
          control_after_generate="fixed",acceleration="full")
    g.add(20,"PreviewAny","采样与读取报告",(z,619,385,571),"sample",{"source":(4,1)})
    g.add(5,"T8MAGI2NativeVAELoader","画面与声音分离",(out,100,385,208),"output",{"samples":(4,0)},
          video_decoder="turbo_vae",audio_decoder="ear_vae.pyt",tile_size=256)
    g.add(28,"VAEDecode","原生 VAE 解码",(out,392,385,125),"output",{"samples":(5,0),"vae":(5,1)})
    video={"images":(28,0),"fps":(5,4)}
    if values["sound"]:
        g.add(29,"VAEDecodeAudio","原生音频解码",(out,587,385,123),"output",{"samples":(5,2),"vae":(5,3)})
        video["audio"]=(29,0)
    g.add(6,"CreateVideo","合成有声视频" if values["sound"] else "仅输出画面",
          (out,792,385,269),"output",video,fps=float(fps),bit_depth="auto",
          color_space="sRGB",chroma_subsampling="auto",codec="none")
    g.add(7,"SaveVideo","保存本地 MP4",(save,100,385,499),"output",{"video":(6,0)},
          filename_prefix="video/MAGI2-T8/local",format="mp4",**{"format.codec":"auto","codec":"auto"})
    g.add(21,"MarkdownNote","本地推理设置",(save,693,385,416),"prompt",
          text=f"本地 {model.upper()} · {w} × {h} · {fps:g} fps · {steps} 步。\n\n"
               "保留素材连接、提示词、请求时长和种子。多参输入按图、视频、独立音频编号。检查参考组的合计时长，超长素材请先裁剪。\n\n"
               "本图在本地推理，画面和时间长度可能与服务端不同。可在 MODEL 线上串联原生模型 LoRA 加载器。")
    return g.canvas("T8-local-"+values["mode"]),g.api


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path,help="New .json canvas. An _api.json companion is created too.")
    p.add_argument("--node",help="Select a specific partner node ID")
    p.add_argument("--size",help="Local WIDTHxHEIGHT, such as 848x480")
    p.add_argument("--model",choices=MODELS,default="int4")
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--fps",type=float,choices=FPS_CHOICES,default=12.5)
    args=p.parse_args()
    if args.out.suffix.lower()!=".json":p.error("Please name a new .json workflow")
    api=args.out.with_name(args.out.stem+"_api.json")
    if args.out.exists() or api.exists():p.error("Choose a new output path. Existing files are kept.")
    try:
        data=json.loads(args.source.read_text(encoding="utf-8-sig"))
        scene,request=build(data,uid=args.node,size=args.size,model=args.model,steps=args.steps,fps=args.fps)
    except (KeyError,IndexError,TypeError,OSError,ValueError) as e:p.error(str(e))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for path,item in ((args.out,scene),(api,request)):
        with path.open("x",encoding="utf8")as f:
            json.dump(item,f,ensure_ascii=False,indent=2,allow_nan=False)
        print(path)
    params=request["4"]["inputs"]
    print(params["width"],"x",params["height"],"at",params["fps"],"fps ·",params["steps"],"steps")


if __name__=="__main__":main()
