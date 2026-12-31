"""Sand AI's MAGI-2 Euler schedules adapted for an interruptible ComfyUI sampler."""
from contextlib import closing
import hashlib
import logging
import math
import time
from pathlib import Path

import torch

from . import grouped
from .data_proxy import References, Sequence
from .references import ReferenceLatents, reference_token_count, validate_reference_latents
from .stream import StreamingTransformer, config
from .t8_solver import VelocityHistory
from .t8_checkpoint import audio_stats
from .t8_int4 import profile_fusion
from .t8_attention import diffusion_step, profile_attention
from .t8_rate import RATES, RATE_ERROR, TRIMMED_RATES, target as _target_frames
from . import t8_resume, t8_time, t8_routing
from .t8_sequence import ClipGroup, Shots

log = logging.getLogger(__name__)


def _storage_bytes(path=Path("/proc/self/io")):
    """Linux bytes fetched from storage by the ComfyUI process, excluding page-cache hits."""
    try:
        for line in path.read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.partition(":")[2])
    except (OSError, ValueError):
        pass
    return None


def lengths(seconds, fps):
    if not math.isfinite(seconds) or seconds <= 0 or fps not in RATES:
        raise ValueError("Expected a positive duration. " + RATE_ERROR)
    frames = seconds * fps
    if abs(frames - round(frames)) < 1e-6:
        frames = round(frames)
    tail = int(fps == 25)
    video = max(1, math.ceil((frames - 1 - tail) / 4) + 1)
    duration = (1 + 4*(video - 1) + tail) / fps
    return video, max(1, math.ceil(duration * 44100 / 1024))


def _noise(shape, seed, stream, device):
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    g = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63)-1))
    return torch.randn((1, *shape), generator=g, device="cpu", dtype=torch.float32)[0].to(device)


def _prepare_refs(references, root, device):
    """Validate reference latents, normalize unnormalized reference audios, and move to `device`."""
    if references is None:
        return References()
    if not isinstance(references, (References, ReferenceLatents)):
        raise TypeError(f"Expected References or ReferenceLatents, got {type(references).__name__}")
    validate_reference_latents(references)
    audios = list(references.audios)
    if isinstance(references, ReferenceLatents) and audios and not references.audio_normalized:
        from .ear_vae import normalize_latents
        stats = audio_stats(root)
        if not stats.is_file():
            raise FileNotFoundError(f"Missing audio_latent_stats.safetensors in {root}")
        audios = [normalize_latents(a, stats) for a in audios]
    return References(
        audios=[a.to(device=device, dtype=torch.float32) for a in audios],
        images=[i.to(device=device, dtype=torch.float32) for i in references.images],
        videos=[v.to(device=device, dtype=torch.float32) for v in references.videos],
        audio_parents=list(references.audio_parents),
    )


@torch.inference_mode()
def sample(root, swap, text, width, height, seconds, fps, steps, seed, device,
           first_frame=None, progress=lambda done, total: None, interrupt=lambda: None,
           *, files=None, session=None, references=None, variants=1, acceleration="full", metrics=None,
           advanced=None, shot_plan=None, step_cache=None):
    """Joint audio and video denoising with optional clean first-frame and R2V reference conditioning."""
    from .t8_hybrid import selected_options
    swap=selected_options(swap,device)
    if width % 16 or height % 16 or min(width, height) < 32 or steps < 1:
        raise ValueError("Width and height must be multiples of 16, and steps must be positive")
    separate = isinstance(text, Shots)
    if step_cache is not None and (shot_plan is None or
            (swap.projection_policy,swap.attention,swap.int4_kernel,swap.expert_policy)!=
            ("per_clip","dense","aligned","full")):
        raise ValueError("整轮输入缓存仅限 per_clip、dense、aligned、full 的独立分镜采样。")
    if separate:
        if not (variants == len(text.items) and (variants >= 2 or shot_plan is not None)) or references is not None:
            raise ValueError("Assign one prompt and its own optional references to each shot")
    elif text.ndim != 2 or text.shape[1] != 5120 or not len(text):
        raise ValueError("Expected MAGI-2 Qwen prompt features [tokens, 5120]")
    if not isinstance(variants, int) or not 1 <= variants <= 12:
        raise ValueError("Expected 1 to 12 independent variants")
    if shot_plan is not None:
        from .t8_shot_steps import ShotEuler, StepPlan
        if not isinstance(shot_plan, StepPlan) or advanced is not None or acceleration != "full":
            raise ValueError("分镜独立步数需要完整双时间表。")
        shot_plan.validate(text, steps, variants)
        if shot_plan.sizes and first_frame is not None:
            raise ValueError("不同分辨率的分镜无法共用一个首帧，请改用分镜各自的参考素材。")
        if any(shot_plan.delays) and swap.attention != "dense":
            raise ValueError("错峰分镜需要 dense 注意力以保留逐镜的起始保护。")
        if swap.expert_policy != "full":
            raise ValueError("分镜独立步数按每镜的时间表完整推理，请将专家策略设为 full。")
    time_mode = acceleration in t8_time.MODES
    groups = t8_time.plan(acceleration, steps, variants)
    grouped_shots = shot_plan is not None and bool(shot_plan.modes)
    if grouped_shots:
        from .t8_shot_groups import GroupedEuler
        if not shot_plan.grouped:
            raise ValueError("分组采样前需要按位置数排好分镜时间表。")
        groups = (1,)*len(shot_plan.grouped)
    rounds = len(groups) if grouped_shots else steps
    solver = VelocityHistory("full" if time_mode else acceleration, steps)
    started = time.perf_counter()
    from .t8_win_memory import start_report
    memory = start_report(metrics)
    t, a = lengths(seconds, fps)
    grid = (t, height // 16, width // 16)
    grids = ([(t,h//16,w//16) for w,h in shot_plan.sizes]
             if shot_plan is not None and shot_plan.sizes else None)
    if first_frame is not None:
        if tuple(first_frame.shape) != (48, 1, *grid[1:]):
            raise ValueError("Match Encode Frame width and height to the sampler")
        first_frame = first_frame.to(device)
    refs = None if separate else _prepare_refs(references, root, device)
    cfg = config()
    ec = cfg.evaluation_config
    interrupt()
    from .t8_sequence import seeds_for
    seeds = (shot_plan.seeds(seed) if shot_plan is not None else
             seeds_for(seed, range(variants), text.assigned if separate else ()))
    if advanced is not None and (separate or variants!=1 or acceleration!="full" or len(advanced.schedule)!=steps+1):
        raise ValueError("高级采样需要单条完整双时间表。")
    schedule = (advanced.schedule if advanced is not None else torch.linspace(1.,0.,steps+1,device="cpu"))
    vt = ec.shift * schedule / (1 + (ec.shift - 1)*schedule)
    at = ec.audio_shift * schedule / (1 + (ec.audio_shift - 1)*schedule)
    if advanced is None:
        if grids is None:
            video = torch.stack([_noise((48, *grid), s, "base_video", device) for s in seeds])
        else:
            video = torch.cat([_noise((48,*g),s,"base_video",device).flatten()
                               for g,s in zip(grids,seeds,strict=True)])
        audio = torch.stack([_noise((a, 64), s, "base_audio", device) for s in seeds])
    else:
        video,audio = advanced.begin(vt,at,device)
        if tuple(video.shape)!=(1,48,*grid) or tuple(audio.shape)!=(1,a,64):
            raise ValueError("高级采样噪声与音视频长度不同。")
        if metrics is not None:
            metrics.update(advanced_sampler="euler", schedule=schedule.tolist(),
                           video_sigmas=vt.tolist(),audio_sigmas=at.tolist())
            if getattr(advanced,"paired",None) is not None:
                metrics["paired_integration"]=advanced.paired.info()
    def make_sequence(feature, cond, shape=grid):
        seq = Sequence(ec.data_proxy_config, grid=shape, fps=fps, stride=4, audio_len=a,
                       text=feature.to(device), refs=cond, device=device)
        seq.protected_prefix = shape[1] * shape[2] if first_frame is not None else 0
        return seq
    if shot_plan is not None:
        sources = {}
        items = []
        for j,(index, (feature, cond)) in enumerate(zip(shot_plan.sources, text.items)):
            if index not in sources:
                shape = grids[j] if grids is not None else grid
                sources[index] = make_sequence(feature, _prepare_refs(cond, root, device),shape)
            items.append(sources[index])
        seq = ClipGroup(items,spatial=grids is not None)
    elif separate:
        seq = ClipGroup(make_sequence(feature, _prepare_refs(cond, root, device))
                        for feature, cond in text.items)
    else:
        seq = make_sequence(text, refs)
    layers = cfg.arch_config.num_layers
    signature = (grid, a, fps, seeds, steps, layers, ec.shift, ec.audio_shift, swap.attention,
                 swap.int4_kernel, swap.fast_grouped_mm, str(device))
    if swap.expert_policy != "full":
        signature += (swap.expert_policy,)
    if getattr(swap,"projection_policy","packed") != "packed":
        signature += ("projection",swap.projection_policy)
    banks = getattr(swap,"expert_banks",())
    opening = getattr(swap,"int4_opening",0)
    retained = getattr(swap,"int4_layers",())
    priority = getattr(swap,"int4_priority","off")
    resume_files = files
    if banks:
        signature += ("expert_banks","magi2-fitq2-v1")
        if priority!="off":
            signature += ("expert_priority_v1",priority)
        if retained or opening:
            from .t8_hybrid import check_prefix
            check_prefix(shot_plan,opening)
            signature += ("expert_precision_v1",opening,retained)
        resume_files = [*(files or sorted(Path(root).glob("*.safetensors"))),*banks]
    checkpoint = (t8_resume.checkpoint_path(root,resume_files,text,first_frame,refs,signature)
                  if acceleration == "full" and not separate and advanced is None else None)
    done = 0
    group_size = 1

    def advance():
        nonlocal done
        done += group_size
        if memory is not None:
            memory.observe()
        progress(done, rounds*layers)

    args = (root, swap, device, advance, interrupt, cfg.arch_config)
    scope = (session.open(*args, files=files) if session is not None
             else closing(StreamingTransformer(*args, files=files)))
    with (scope as model, profile_fusion(metrics), profile_attention(metrics, swap.attention),
          t8_routing.profile(swap.expert_policy,variants,metrics) as budget):
        mixed = None
        shot_model = model
        if shot_plan is not None:
            mixed = (GroupedEuler if grouped_shots else ShotEuler)(shot_plan, seq, ec.shift, ec.audio_shift)
            if step_cache is not None:
                shot_model = step_cache.bind(model)
        if mixed is None and hasattr(model, "bind_sequence"):
            model.bind_sequence(seq, variants)
        step_seconds = t8_resume.restore(checkpoint,video,audio,steps)
        resumed = len(step_seconds)
        if resumed:
            solver.evaluated.extend(range(1,resumed+1))
            done = layers * resumed
            progress(done, steps * layers)
        ref_tokens = ([reference_token_count(cond) for _, cond in text.items]
                      if separate else reference_token_count(refs))
        if mixed is not None:
            log.info("T8 MAGI-2 grids %s, %d shared passes, up to %d tokens",
                     list(shot_plan.steps), rounds, shot_plan.peak([s.valid for s in seq.clips])[0])
        elif separate:
            log.info("MAGI-2 sampling %d independent prompts, %d tokens", variants, seq.total)
        elif ref_tokens:
            log.info("MAGI-2 sampling %d tokens (%d video, %d audio, %d text, %d reference)",
                     seq.valid, seq.V, seq.A, len(text), ref_tokens)
        else:
            log.info("MAGI-2 sampling %d tokens, %d video latents and %d audio latents", seq.valid, t, a)
        if model.cache and model.cache.frozen:
            log.info("MAGI-2 reusing %.2f GiB of RAM and %.2f GiB of VRAM", *model.cache.used_gib())
        else:
            limits = model.cache.limits_gib() if model.cache else (0, 0)
            log.info("MAGI-2 initial cache limits are %.2f GiB of RAM and %.2f GiB of VRAM", *limits)
        if swap.fast_grouped_mm:
            if grouped.triton is None:
                reason = "Triton is unavailable"
            elif video.device.type != "cuda" or torch.cuda.get_device_capability(video.device)[0] < 8:
                reason = "fast grouped multiplication requires a CUDA device with compute capability 8.0+"
            elif video.device in grouped._failed_devices:
                reason = "the Triton kernel previously failed on this device"
            else:
                reason = None
            if reason:
                log.warning("MAGI-2 using PyTorch expert projections because %s. Sampling may be slower.", reason)
        previous = []
        feedback = acceleration == "time_feedback"
        endpoint = (t8_time.Quadrature(acceleration,(video,audio),first_frame)
                    if time_mode and max(groups) > 1 and not feedback else None)
        bound = variants
        i = resumed
        read_stats = []
        vram_stats = []
        staging = getattr(model, "_staging", None)
        unmapped_start = getattr(staging, "unmapped_layers", 0)
        cache_start = getattr(getattr(model, "cache", None), "direct_cache_bytes", 0)
        bulk = getattr(getattr(model, "cache", None), "bulk", None)
        bulk_start = getattr(bulk,"transferred",0),getattr(bulk,"hits",0),getattr(bulk,"physical",0)
        if budget is not None and getattr(getattr(model,"cache",None),"rotate_rows",False):
            budget.track_rows = True
        for scan,group_size in enumerate(groups[resumed:],resumed):
            if opening:
                model.int4_opening=scan<opening
            interrupt()
            if hasattr(staging,"last_scan"):
                staging.last_scan = i+group_size>=rounds
            if budget is not None:
                budget.steps = steps
                budget.first = i
                if getattr(budget,"track_rows",False):
                    budget.last_scan = i+group_size>=rounds
            before = _storage_bytes()
            if metrics is not None and staging is not None:
                raw_before = (getattr(staging,"direct_bytes",0),getattr(staging,"read_seconds",0.),
                              getattr(staging,"slow_batches",0),getattr(staging,"skipped_bytes",0),
                              getattr(staging,"slow_seconds",0.),getattr(staging,"stripe_bytes",0),
                              getattr(staging,"primary_seconds",0.),getattr(staging,"stripe_seconds",0.))
            start = time.perf_counter()
            if mixed is not None:
                with diffusion_step(i, steps if shot_plan is None else None, group_size):
                    current_count, work_count = mixed.advance(i, shot_model, video, audio, first_frame)
                if step_cache is not None:
                    if step_cache.count!=i+1:
                        raise RuntimeError("MAGI-2 分镜缓存与采样时间表不一致。")
                    if shot_model.hit:
                        done += layers
                        progress(done,rounds*layers)
                solver.evaluated.append(i+1)
            elif time_mode:
                packed = group_size * variants
                if packed != bound:
                    model.bind_sequence(seq, packed)
                    bound = packed
                _, secant, correction = t8_time.MODES[acceleration]
                with diffusion_step(i, steps if shot_plan is None else None, group_size):
                    t8_time.block(seq,model,(video,audio),(vt,at),i,group_size,previous,first_frame,
                                  secant=secant,correction=correction,endpoint=endpoint,feedback=feedback)
                solver.evaluated.extend(range(i+1,i+group_size+1))
            else:
                times = vt[i].repeat(t)
                if first_frame is not None:
                    video[:, :, :1].copy_(first_frame)
                    times[0] = 0
                clock = (float(vt[i]), float(at[i]))
                predicted = solver.predict(i, clock)
                if predicted is None:
                    with diffusion_step(i, steps if shot_plan is None else None, group_size):
                        v, u = seq.forward_many(model, video, times, audio, clock[1])
                    solver.update(i, clock, (v, u))
                else:
                    v, u = predicted
                    done += layers
                    progress(done, steps * layers)
                if advanced is None:
                    video.sub_(v * (vt[i] - vt[i+1]).to(device))
                    audio.sub_(u * (at[i] - at[i+1]).to(device))
                else:
                    advanced.advance(i,video,audio,v,u,vt,at,first_frame)
                if first_frame is not None:
                    video[:, :, :1].copy_(first_frame)
                del v, u, predicted
            if not (torch.isfinite(video).all() & torch.isfinite(audio).all()).item():
                raise FloatingPointError(f"Nonfinite MAGI-2 latents after step {i+group_size}")
            if i == 0:
                used = model.cache.used_gib() if model.cache else (0, 0)
                log.info("MAGI-2 cached %.2f GiB in RAM and %.2f GiB in VRAM after step 1", *used)
                if getattr(swap, "fitq_residency", "off") != "off" and getattr(model, "fitq", False):
                    from .t8_fitq_residency import report
                    state = report(model.cache)
                    if state.get("fitq_row_ready_bytes"):
                        log.info("T8 FITQ %s 专家已常驻 %.2f GiB，覆盖 %d 层，共 %d 份。",
                                 state.get("fitq_cache_backend", swap.io_profile),
                                 state["fitq_row_ready_bytes"]/2**30, state["fitq_row_layers"],
                                 state["fitq_row_ready"])
                    else:
                        log.info("T8 FITQ 本轮未保留专家缓存，%s。",
                                 state.get("fitq_cache_reason", "请检查可用内存、预取缓冲区和模型分片"))
            elif getattr(model.cache, "fitq_pread", False):
                log.info("T8 FITQ Linux pread 专家累计内存命中 %.2f GiB，文件请求 %.2f GiB，回退 %d 次。",
                         getattr(staging, "row_hit_bytes", 0)/2**30,
                         getattr(staging, "direct_bytes", 0)/2**30,
                         getattr(staging, "pread_retries", 0))
            elapsed = time.perf_counter() - start
            after = _storage_bytes()
            step_seconds.append(round(elapsed, 5))
            if metrics is not None and staging is not None:
                nbytes = getattr(staging,"direct_bytes",0)-raw_before[0]
                if video.is_cuda:
                    vram_stats.append({
                        "last_step":i+group_size,
                        "allocated_gib":round(torch.cuda.memory_allocated(video.device)/2**30,3),
                        "reserved_gib":round(torch.cuda.memory_reserved(video.device)/2**30,3)
                    })
                seconds_read = getattr(staging,"read_seconds",0.)-raw_before[1]
                slow = getattr(staging,"slow_batches",0)-raw_before[2]
                skipped = getattr(staging,"skipped_bytes",0)-raw_before[3]
                if nbytes:
                    read_stats.append(dict(last_step=i+group_size, bytes=nbytes, omitted_bytes=skipped,
                                           seconds=round(seconds_read,4), slow_batches=slow,
                                           slow_seconds=round(getattr(staging,"slow_seconds",0.)-raw_before[4],4),
                                           GBps=round(nbytes/max(1.e-8,seconds_read)/1e9,3)))
                    secondary = getattr(staging,"stripe_bytes",0)-raw_before[5]
                    if secondary:
                        read_stats[-1].update(
                            primary_bytes=nbytes-secondary, secondary_bytes=secondary,
                            primary_seconds=round(getattr(staging,"primary_seconds",0.)-raw_before[6],5),
                            secondary_seconds=round(getattr(staging,"stripe_seconds",0.)-raw_before[7],5))
            i += group_size
            if i < rounds:
                t8_resume.save(checkpoint,video,audio,step_seconds)
            label = f"{group_size} clocks" if group_size>1 else "model" if solver.evaluated[-1]==i else "predicted"
            if mixed is not None:
                label = f"model, {work_count} evaluations"
                if step_cache is not None and shot_model.hit:
                    label = f"cached, {work_count} evaluations"
            log.info("T8 MAGI-2 step %d/%d (%s, %d seed(s)) in %.2f s",i,rounds,label,
                     current_count if mixed is not None else variants,elapsed)
            if before is not None and after is not None and after >= before and elapsed > 0:
                gb = (after - before) / 1e9
                log.info("ComfyUI read %.2f GB from storage (%.2f GB/s across the step)", gb, gb / elapsed)
        if endpoint is not None:
            video, audio = endpoint.state
        video, audio = video.cpu(), audio.cpu()
        if grids is not None:
            video = mixed.unpack(video)
        if metrics is not None:
            from .t8_gather import window
            if memory is not None:
                memory.finish(metrics)
            # FITQ and mixed precision create their bulk reader lazily on
            # the first layer. Only subtract counters from the same reader.
            current_bulk = getattr(getattr(model, "cache", None), "bulk", None)
            if current_bulk is not bulk:
                bulk, bulk_start = current_bulk, (0, 0, 0)
            selected = getattr(staging, "_t8_volumes", None)
            if selected is not None:
                metrics["auto_storage"] = selected.mode
            shards = getattr(staging, "shards", None)
            if shards:
                metrics.update(shard_readers=len(shards.handles), shard_reader_uses=shards.hits)
            metrics.update(io_profile=swap.io_profile, staged_reads=read_stats, gpu_memory=vram_stats,
                           read_limit_gbps=getattr(staging,"read_limit_gbps",0.),
                           primary_limit_gbps=getattr(getattr(staging,"primary_budget",None),"gbps",0.),
                           primary_burst_gb=getattr(getattr(staging,"primary_budget",None),"burst",0.),
                           device_row_fill_bytes=getattr(staging,"device_fill_bytes",0),
                           device_row_hit_bytes=getattr(staging,"device_hit_bytes",0),
                           pacing_seconds=round(getattr(staging,"pace_seconds",0.),4),
                           io_window=swap.io_window, join_requested=window(swap,budget is not None),
                           ram_policy=swap.ram_policy, expert_policy=swap.expert_policy,
                           projection_policy=getattr(swap,"projection_policy","packed"),
                           direct_cache_bytes=getattr(model.cache, "direct_cache_bytes", 0) - cache_start,
                           prior_direct_cache_bytes=cache_start,
                           bulk_cache_bytes=getattr(bulk,"transferred",0)-bulk_start[0],
                           bulk_cache_hits=getattr(bulk,"hits",0)-bulk_start[1],
                           bulk_disk_bytes=getattr(bulk,"physical",0)-bulk_start[2],
                           ram_uncompressed_bytes=getattr(model.cache, "raw_in_ram", 0),
                           ram_compressed_bytes=getattr(model.cache, "packed_in_ram", 0),
                           packed_bytes=getattr(staging, "packed_bytes", 0),
                           packed_raw_bytes=getattr(staging, "packed_raw_bytes", 0),
                           packed_batches=getattr(staging, "packed_batches", 0),
                           direct_bytes=getattr(staging, "direct_bytes", 0),
                           unmapped_layers=getattr(staging, "unmapped_layers", 0) - unmapped_start,
                           stripe_bytes=getattr(staging, "stripe_bytes", 0),
                           pread_retries=getattr(staging, "pread_retries", 0),
                           row_fill_bytes=getattr(staging, "row_fill_bytes", 0),
                           row_hit_bytes=getattr(staging, "row_hit_bytes", 0),
                           overlapped_row_batches=getattr(staging, "row_overlap", 0),
                           deferred_fills=getattr(staging, "deferred_fills", 0),
                           replaced_rows=getattr(staging, "replaced_rows", 0),
                           slab_h2d_bytes=getattr(staging,"h2d_bytes",0),
                           slab_h2d_omitted=getattr(staging,"h2d_omitted",0),
                           slab_h2d_partial=getattr(staging,"h2d_partial",0),
                           slab_h2d_grouped=getattr(staging,"h2d_grouped",0),
                           layer_cache_hits=getattr(getattr(staging,"prepared",None),"hits",0),
                           layer_cache_bytes=getattr(getattr(staging,"prepared",None),"used",0),
                           skipped_bytes=getattr(staging, "skipped_bytes", 0),
                           overlapped_batches=getattr(staging, "overlapped_batches", 0),
                           overlapped_retries=getattr(staging, "overlapped_retries", 0),
                           primed_batches=getattr(staging, "primed_batches", 0))
            if getattr(model,"fitq",False) or banks:
                from .t8_checkpoint import fitq_encoding
                fitq_bpw, expert_codes = fitq_encoding(Path(banks[0]).parent if banks else root)
                metrics.update(fitq_dense_requested=getattr(swap,"fitq_dense","bf16"),
                               fitq_experts_requested=getattr(swap,"fitq_experts","bf16"),
                               fitq_qk_rope_requested=getattr(swap,"fitq_qk_rope","auto"),
                               fitq_precision_window=getattr(swap,"fitq_precision_window","all"))
                metrics.update(weight_format="convrot-int4+fitq-experts" if banks else "magi2-fitq2-v1",
                               fitq_bpw=fitq_bpw,expert_format=expert_codes,expert_bank_count=len(banks) or 36,
                               fitq_row_bytes=getattr(model.cache,"fitq_row_bytes",0))
                mirror_state = getattr(getattr(staging,"_t8_fitq_mirror",None),"state",None)
                if mirror_state is not None and hasattr(mirror_state,"stats"):
                    metrics["fitq_mirror"] = mirror_state.stats()
                if getattr(swap,"fitq_residency","off")!="off":
                    from .t8_fitq_residency import report
                    metrics.update(fitq_residency_requested=swap.fitq_residency,
                                   **report(model.cache))
                if swap.ram_policy=="fitq_stream":
                    metrics.update(core_read_bytes=getattr(model.cache,"core_read_bytes",0),
                                   core_reads=getattr(model.cache,"core_reads",0),
                                   core_window_bytes=getattr(model.cache,"core_window_bytes",0),
                                   bf_cache_raw=getattr(model.cache,"bf_cache_raw",0),
                                   bf_cache_bytes=getattr(model.cache,"bf_cache_bytes",0),
                                   bf_cache_count=getattr(model.cache,"bf_cache_count",0))
                if priority!="off":
                    history=getattr(model,"priority_history",[])
                    metrics.update(int4_priority=priority,
                                   dynamic_layers_by_pass=[len(row) for row in history],
                                   mixed_parallel_layers_by_pass=[
                                       sum(bool(b.get("interleaved")) for b in row) for row in history],
                                   mixed_parallel_read_seconds=[
                                       round(sum(b.get("read_service",(0.,0.))[j]
                                                 for row in history for b in row),5) for j in (0,1)],
                                   dynamic_peak_bytes=max((b["workspace"] for row in history for b in row),default=0),
                                   dynamic_terms=[sum(b["terms"][j] for row in history for b in row) for j in (0,1)],
                                   dynamic_read_bytes=[sum(b["transfers"][j] for row in history for b in row) for j in (0,1)])
                if banks and (retained or opening or priority!="off"):
                    actual=getattr(model,"int4_history",[])
                    metrics.update(int4_layers=list(retained),int4_opening=opening,
                                   int4_expert_layers_by_pass=[len(row) for row in actual],
                                   int4_indices_by_pass=actual)
            if mixed is not None:
                metrics.update(shot_plan.report())
                metrics["peak_shot_tokens"] = shot_plan.peak([s.valid for s in seq.clips])[0]
            metrics.update(seeds=seeds, steps=steps, mode=acceleration, variants=variants, resumed_steps=resumed,
                           tokens_per_clip=[s.valid for s in seq.clips] if separate else seq.valid,
                           reference_tokens=ref_tokens,
                           evaluated_steps=solver.evaluated, full_passes=len(groups) if time_mode else len(solver.evaluated),
                           time_groups=list(groups) if time_mode else None,
                           forecast_inputs=steps-len(groups) if time_mode else 0,
                           step_seconds=step_seconds, seconds_sampling=round(time.perf_counter()-started, 5),
                           cache_gib=model.cache.used_gib() if model.cache else (0, 0),
                           int4_requested=swap.int4_kernel, experts_per_batch=swap.experts_per_batch,
                           chunk=swap.token_chunk, width=width, height=height, fps=fps,
                           frames=_target_frames(seconds, fps) if fps in TRIMMED_RATES else 1 + 4*(t-1) + int(fps == 25))
            if fps in TRIMMED_RATES:
                metrics.update(codec_frames=1 + 4*(t-1), native_rate=float(fps))
            if grouped_shots:
                metrics.update(mode="shot_groups",evaluated_steps=list(range(1,steps+1)),
                               forecast_inputs=sum(metrics["shot_forecasts"]),full_passes=rounds)
            if mixed is not None and step_cache is not None:
                metrics.update(planned_passes=rounds,reused_passes=list(step_cache.hits),
                               full_passes=rounds-len(step_cache.hits))
        if checkpoint:
            checkpoint.unlink(missing_ok=True)
        if variants == 1:
            return video[0], audio[0]
        return video, audio
