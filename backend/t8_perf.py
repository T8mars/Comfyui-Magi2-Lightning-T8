"""Compact ComfyUI status lines that keep estimated and measured times apart."""
from __future__ import annotations

def _execution(stats):
    """Report counters independently. A sparse INT8 call increments both."""
    messages = []
    hybrid = stats.get("weight_format") == "convrot-int4+fitq-experts"
    fitq = hybrid or stats.get("weight_format") == "magi2-fitq2-v1"
    if fitq:
        if hybrid and 'int4_expert_layers_by_pass' in stats:
            sizes=stats['int4_expert_layers_by_pass']
            if sizes:
                fixed="、".join(map(str,stats.get("int4_layers",()))) or "无"
                note=(f"混合加载，实际执行 {len(sizes)} 轮，按顺序使用的 INT4 专家层数为 "
                      +"、".join(map(str,sizes))+f"。固定保留的层号为 {fixed}。")
                if stats.get("int4_priority","off")!="off":
                    a,b=stats["dynamic_terms"]
                    note+=f"其余层逐镜选精度，策略 {stats['int4_priority']}，逐镜投影和对齐归约。"
                    if a+b:note+=f"混合层中 INT4 分支占 {a/(a+b):.1%}。"
                else:
                    note+="每轮共 36 个专家层，其余层用 FITQ。"
                messages.append(note)
            else:
                messages.append("混合加载，本次未执行新的专家计算。")
        elif hybrid:
            messages.append(f"INT4 主干搭配 {stats.get('expert_bank_count', 36)} 层 FITQ 路由专家。"
                            "混合权重可能改变画面和声音。")
        else:
            messages.append(f"已加载 FITQ {stats.get('fitq_bpw', '2.25')} bpw，专家权重按需解码。量化模型可能改变画面和声音。")
        messages.append(f"FITQ 融合投影 {stats.get('fitq_fused_calls',0)} 次，"
                        f"独立解码 {stats.get('fitq_decode_calls',0)} 次，回退 {stats.get('fitq_fallbacks',0)} 次。")
        if stats.get("fitq_residency_requested"):
            auto=stats["fitq_residency_requested"]=="auto"
            if stats.get("fitq_cache_backend") == "linux_direct":
                messages.append("Linux 优先并行直读。模型盘不支持时自动使用缓冲读取，详见日志。")
            if stats.get("fitq_cache_backend") == "linux_pread":
                messages.append("Linux pread 读取。统计的是文件请求量，可能命中系统页缓存。")
                if stats.get("pread_retries"):
                    messages.append(f"读取失败后改用映射副本 {stats['pread_retries']} 次。")
            if auto and "fitq_auto_limit_bytes" in stats:
                messages.append(f"自动内存，可用 {stats['fitq_auto_available_bytes']/2**30:.2f} GiB，"
                                f"权重缓存上限 {stats['fitq_auto_limit_bytes']/2**30:.2f} GiB。")
                if stats.get("fitq_auto_released_bytes",0):
                    messages.append(f"内存紧张，分步释放了 {stats['fitq_auto_released_bytes']/2**30:.2f} GiB 专家缓存。")
            if stats.get("fitq_row_ready_bytes",0)>0:
                messages.append(f"FITQ 专家常驻 {stats['fitq_row_ready_bytes']/2**30:.2f} GiB，"
                                f"已装入 {stats['fitq_row_ready']} 份专家权重，覆盖 {stats['fitq_row_layers']} 层。"
                                "这部分已包含在主机缓存内。")
            elif stats.get("fitq_cache_reason"):
                messages.append(f"当前未保留专家缓存，{stats['fitq_cache_reason']}。")
            elif auto and "fitq_auto_limit_bytes" in stats:
                messages.append("当前未保留专家缓存，将继续按需读取。请检查剩余内存和预取缓冲区。")
            else:
                messages.append("本轮未建立专家缓存。检查可用内存、预取和 auto_nvme 设置。")
        for kind,label in (("dense","稠密层"),("experts","专家层")):
            requested=stats.get("fitq_"+kind+"_requested","bf16")
            if requested in ("int8","fp8"):
                op="expert" if kind=="experts" else kind
                count=stats.get("fitq_"+op+"_"+requested+"_calls",0)
                if count:
                    messages.append(f"FITQ {label} {requested.upper()} 已执行 {count} 次。其余投影沿用原生计算。")
                elif kind=="experts" and requested=="fp8" and stats.get("fitq_bpw")=="2.25":
                    messages.append("FITQ 2.25 的专家编码超出 FP8 精确表示范围，保留原生计算。")
                else:
                    messages.append(f"FITQ {label} {requested.upper()} 未执行，请检查显卡、运行环境和分组设置。")
        if stats.get("fitq_pair_int8_calls",0):
            messages.append(f"专家选行与激活量化融合 {stats['fitq_pair_int8_calls']} 次。")
        if stats.get("fitq_fast_fallbacks") or stats.get("fitq_pair_fallbacks"):
            messages.append("部分 FITQ 加速核未通过检查，已回退。")
    requested = stats.get("attention_requested")
    if requested:
        hits = []
        for key,label in (("sage_av_hadamard","sage_av_hadamard"),("sage_av","sage_av"),
                          ("sage_fine","sage_fine"),("sage_triton","sage_triton"),
                          ("sage2","sage2"),("sol","Sol"),("qk_int8","QK INT8"),
                          ("dense","dense")):
            n = stats.get(key+"_calls",0)
            if n:
                hits.append(f"{label} {n} 次")
        if stats.get("sparse_calls"):
            hits.append(f"稀疏计算 {stats['sparse_calls']} 次")
        if hits:
            messages.append(f"注意力选择 {requested}，实测" + "、".join(hits) + "。")
        if stats.get("sol_protected_calls"):
            messages.append(f"Sol 保护规则生效 {stats['sol_protected_calls']} 次。")
        if stats.get("sage_av_protected_calls"):
            messages.append(f"{requested} 使用密集注意力保护 {stats['sage_av_protected_calls']} 次。")
        if stats.get("sage_av_dense_tail_rows"):
            messages.append(f"分窗遇到限制，剩余 {stats['sage_av_dense_tail_rows']} 行以密集注意力计算。")
        missed = [x for x in ("sage_av_hadamard","sage_av","sage_fine","sage_triton","sage2","sol","qk_int8","sparse")
                  if stats.get(x+"_fallbacks")]
        if missed:
            messages.append("注意力发生回退，涉及 " + "、".join(missed) + "。")
    if stats.get("int4_requested")=="aligned" or stats.get("aligned_heads"):
        hits = stats.get("aligned_heads",0)
        if hits:
            messages.append(f"aligned 按专家顺序累加 {hits} 个路由头，其中分段累加 {stats.get('aligned_stream_heads',0)} 个。")
            if not fitq:
                messages.append(f"按 BF16 解包顺序执行的融合投影共 {stats.get('aligned_int4_calls',0)} 次。")
        else:
            messages.append("本次未使用 aligned 的专家累加。" if fitq else "本次未使用 aligned 的 INT4 专家累加。")
    for key in ("dual8","w4a8"):
        if stats.get("int4_requested") == key or stats.get(key+"_calls") or stats.get(key+"_fallbacks"):
            n = stats.get(key+"_calls",0)
            messages.append(f"{key} 专家投影实测 {n} 次，回退 {stats.get(key+'_fallbacks',0)} 次。")
    if stats.get("deferred_scale_calls"):
        messages.append(f"延后缩放投影 {stats['deferred_scale_calls']} 次。")
    return messages

def describe(stats):
    """Use measured sampler time only. Never extrapolate a 'disk-free' speedup."""
    n = max(1, int(stats.get("variants", 1)))
    wall = stats.get("seconds_sampling")
    resumed = int(stats.get("resumed_steps", 0))
    clocks = int(stats.get("steps", 0))
    groups = stats.get("time_groups")
    mode = stats.get("mode", "full")
    policy = stats.get("expert_policy", "full")
    reads = stats.get("staged_reads", ())
    result = []
    if resumed:
        result.append(f"从第 {resumed} 步继续，计时仅含本次执行的采样。")
    if wall is not None:
        result.append(f"采样 {wall:.2f} 秒，共 {n} 条。未计入文本编码、解码与保存。")
    memory = stats.get("windows_memory_bytes")
    if memory:
        parts = []
        for key, label in (("private", "私有提交量"), ("working_set", "工作集")):
            high = memory.get("new_peak_" + key)
            size = memory.get("max_sampled_" + key)
            if high is not None:
                parts.append(f"{label}峰值 {high/2**30:.2f} GiB")
            elif size is not None:
                parts.append(f"{label}观测最高 {size/2**30:.2f} GiB")
        if parts:
            result.append("本次采样期间，ComfyUI 进程的" + "，".join(parts) + "。")
        if "min_available_ram" in memory and "min_available_commit" in memory:
            result.append(f"观测到系统可用内存最低 {memory['min_available_ram']/2**30:.2f} GiB，"
                          f"可用提交额度最低 {memory['min_available_commit']/2**30:.2f} GiB。")
        if stats.get("cache_gib"):
            ram, vram = stats["cache_gib"]
            result.append(f"采样结束时，模型缓存占用内存 {ram:.2f} GiB、显存 {vram:.2f} GiB。")
    if n > 1 and not resumed and wall is not None:
        result.append(f"每条平均采样 {wall/n:.2f} 秒，整批完成后输出。")
    if stats.get("shot_steps"):
        if stats.get("selected_outputs"):
            slots = "、".join(str(i) for i in stats["selected_outputs"])
            result.append(f"只重跑成片 {slots}，保留原分镜的种子。")
        if stats.get("shot_sizes"):
            sizes = "、".join(f"{w}×{h}"for w,h in stats["shot_sizes"])
            result.append(f"按输出顺序使用尺寸 {sizes}。")
        plan = "、".join(str(x) for x in stats["shot_steps"])
        if stats.get("shot_profiles"):
            profiles = "、".join(stats["shot_profiles"])
            numbers = "、".join(str(k)for k in stats["shot_forecasts"])
            result.append(f"按输出顺序分别采样 {plan} 步，时间策略为 {profiles}，"
                          f"各镜有 {numbers} 个输入来自预测。合计 {stats['shot_intervals']} 个时刻，"
                          f"共用 {stats['full_passes']} 轮模型读取。")
        else:
            result.append(f"按输出顺序分别完整采样 {plan} 步，合计 {stats['shot_intervals']} 个时刻，"
                          f"共用 {stats.get('full_passes',clocks)} 轮模型读取。")
        if stats.get("reused_passes"):
            hits="、".join(map(str,stats["reused_passes"]))
            result.append(f"计划 {stats['planned_passes']} 轮，其中第 {hits} 轮命中整批输入缓存。")
        if stats.get("shared_first"):
            result.append(f"同一分镜对照复用 {stats['shared_first']} 次相同的首次求值。")
        if stats.get("shared_after_first"):
            result.append(f"同一步数的不同策略又复用了 {stats['shared_after_first']} 次相同输入，"
                          f"去重后共有 {stats['shot_unique_calls']} 个分镜输入。")
        if any(stats.get("shot_delays", ())):
            result.append(f"已错开较短分镜，每轮最多同时计算 {max(stats['shots_computed'])} 条，"
                          f"峰值 {stats['peak_shot_tokens']} 个位置。")
    elif groups:
        count = len(groups)
        predicted = sum(k-1 for k in groups)
        result.append(f"{mode} 使用 {clocks} 个时刻、{count} 轮计算，{predicted} 个输入来自预测。")
    elif clocks:
        count = len(stats.get("evaluated_steps", ()))
        result.append(f"{mode} 共 {clocks} 步，实际求值 {count} 步。")
    if policy != "full":
        result.append(f"已使用 {policy} 筛选专家，画面和声音可能改变。")
    if stats.get("projection_policy") == "per_clip":
        result.append("各分镜按单条尺寸计算投影，共享专家权重读取。")
    result.extend(_execution(stats))
    if stats.get("lora_targets"):
        result.append(f"LoRA 匹配 {stats['lora_targets']} 个投影目标。")
    if reads:
        size = sum(r["bytes"] for r in reads) / 1e9
        seconds = sum(r["seconds"] for r in reads)
        if seconds:
            result.append(f"暂存读取 {size:.2f} GB，平均 {size/seconds:.2f} GB/s。")
        secondary = sum(r.get("secondary_bytes", 0) for r in reads) / 1e9
        if secondary:
            result.append(f"其中主盘 {size-secondary:.2f} GB，副盘 {secondary:.2f} GB。双盘可同时读取。")
        if stats.get("row_hit_bytes"):
            result.append(f"内存命中 {stats['row_hit_bytes']/1e9:.2f} GB 的专家权重。")
        if stats.get("device_row_fill_bytes"):
            result.append(f"显存常驻专家权重 {stats['device_row_fill_bytes']/1e9:.2f} GB，"
                          f"累计命中 {stats.get('device_row_hit_bytes',0)/1e9:.2f} GB。")
        if stats.get("replaced_rows"):
            result.append(f"轮换缓存已更新 {stats['replaced_rows']} 行。")
        if stats.get("primed_batches"):
            result.append(f"提前预取 {stats['primed_batches']} 批专家权重。")
        if stats.get("slab_h2d_partial") and stats.get("slab_h2d_omitted"):
            result.append(f"暂存区向显卡传输 {stats.get('slab_h2d_bytes',0)/1e9:.2f} GB，"
                          f"跳过 {stats['slab_h2d_omitted']/1e9:.2f} GB 的空行区间。")
        limits = []
        if stats.get('read_limit_gbps'):
            limits.append(f"暂存读取限速 {stats['read_limit_gbps']:.2f} GB/s")
        if stats.get('primary_limit_gbps'):
            limits.append(f"主盘持续读速目标 {stats['primary_limit_gbps']:.2f} GB/s"
                          f"（突发额度 {stats.get('primary_burst_gb',0.):.1f} GB）")
        if limits:
            result.append('，'.join(limits)+f"，额外等待 {stats.get('pacing_seconds',0.):.2f} 秒，已计入采样用时。")
        slow = sum(r.get("slow_batches", 0) for r in reads)
        if slow:
            stalled = sum(r.get("slow_seconds", 0.) for r in reads)
            worst = max(reads, key=lambda r: r.get("slow_seconds", 0.))
            result.append(f"低速读取 {slow} 批，共 {stalled:.2f} 秒。"
                          f"第 {worst['last_step']} 步结束的这一轮最明显。"
                          "读取与计算可重叠，不能直接从耗时中扣除。")
    return " ".join(result)
