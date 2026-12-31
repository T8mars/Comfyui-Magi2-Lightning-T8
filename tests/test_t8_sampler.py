"""CPU integration: tiny real dense and routed layers, no downloaded assets."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from backend import magi2, sampler, stream
from backend.magi2_config import Magi2Config, ModelConfig, MoEConfig
from backend.references import ReferenceLatents
from backend.t8_solver import VelocityHistory
from backend.weights import Swap


class SamplingTests(unittest.TestCase):
    def test_sparse_spans_preserve_expert_order_and_limits(self):
        for batch in (1, 3, 8, 32, 128):
            for counts in ([0]*9, [0, 2, 0, 0, 0, 3, 0, 1, 0], [1]*256, [2, 0, 4, 0]*32):
                spans = list(stream._active_spans(counts, batch))
                self.assertTrue(all(0 < b-a <= batch and counts[a] and counts[b-1] for a, b in spans))
                actual = [i for a, b in spans for i in range(a, b) if counts[i]]
                self.assertEqual(actual, [i for i, n in enumerate(counts) if n])
        self.assertEqual(list(stream._active_spans([0, 2, 0, 0, 0, 3, 0], 8)), [(1, 2), (5, 6)])

    def setUp(self):
        torch.manual_seed(480)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = ModelConfig(num_layers=2, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=2,
                          intermediate_size=128, mm_layers=[0], moe_config=MoEConfig(
                              num_experts=4, top_k=2, num_heads=2, moe_layers=[1],
                              expert_intermediate_size=32, shared_expert_intermediate_size=64,
                              modality_specific_expert_intermediate_size=64))
        model = magi2.Magi2Transformer(cfg)
        for name, param in model.named_parameters():
            if "norm" not in name:
                param.data.normal_(0, .04)
        index = {}
        for idx, prefix in enumerate([("pre_adapter.", "post_adapter."), "block.layers.0.", "block.layers.1."]):
            state = {k: v for k, v in model.state_dict().items() if k.startswith(prefix)}
            name = f"mini-{idx}.safetensors"
            save_file(state, self.root / name)
            index.update(dict.fromkeys(state, name))
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
        context = patch.object(sampler, "config", return_value=Magi2Config(arch_config=cfg))
        context.start()
        self.addCleanup(context.stop)
        self.kw = dict(root=self.root, swap=Swap(2, 9, False, False), text=torch.randn(3, 5120),
                       width=32, height=32, seconds=.4, fps=12.5, steps=3, seed=112, device="cpu",
                       first_frame=torch.rand(48, 1, 2, 2),
                       references=ReferenceLatents(images=[torch.randn(48, 1, 2, 2)],
                                                   audios=[torch.randn(5, 64)], audio_parents=[-1]))

    def test_native_16fps_reports_visible_and_codec_frames(self):
        metrics = {}
        video, audio = sampler.sample(**dict(self.kw, fps=16., seconds=.5), metrics=metrics)
        self.assertEqual((metrics["native_rate"], metrics["frames"], metrics["codec_frames"]), (16., 8, 9))
        self.assertEqual((video.shape[1], audio.shape[0]), sampler.lengths(.5, 16.))

    def test_batch_matches_independent_renders_and_scans_once(self):
        calls = []
        with patch.object(stream, "run_layer", wraps=stream.run_layer) as layer:
            metrics = {}
            video, audio = sampler.sample(**self.kw, variants=3, metrics=metrics,
                                          progress=lambda n, total: calls.append((n, total)))
            self.assertEqual(layer.call_count, 6)
        self.assertEqual(calls, [(n, 6) for n in range(1, 7)])
        self.assertEqual(metrics["seeds"], [112, 113, 114])
        self.assertEqual(metrics["full_passes"], 3)
        self.assertEqual(metrics["reference_tokens"], 9)
        self.assertEqual(metrics["frames"], 5)
        for i in range(3):
            v, a = sampler.sample(**dict(self.kw, seed=112+i))
            torch.testing.assert_close(video[i], v, rtol=.025, atol=.025)
            torch.testing.assert_close(audio[i], a, rtol=.025, atol=.025)
            self.assertTrue(torch.equal(video[i, :, :1], self.kw["first_frame"]))
        self.assertFalse(torch.equal(video[0], video[1]))

    def test_memory_interval_covers_only_one_render(self):
        from backend.t8_win_memory import SampledMemory
        from types import SimpleNamespace
        def create(stats):
            return SampledMemory(lambda: SimpleNamespace(private=25, rss=12))
        with patch("backend.t8_win_memory.start_report", side_effect=create):
            for steps in (3, 1):
                stats = {}
                sampler.sample(**dict(self.kw, steps=steps), metrics=stats)
                info = stats["windows_memory_bytes"]
                self.assertEqual(info["samples"], steps * 2 + 2)
                self.assertEqual(info["max_sampled_private"], 25)
                self.assertEqual(info["max_sampled_working_set"], 12)

    def test_warm_cache_bytes_only_count_new_reads(self):
        from contextlib import contextmanager, closing
        from types import SimpleNamespace
        from dataclasses import replace

        @contextmanager
        def open_model(*args, **kwargs):
            with closing(stream.StreamingTransformer(*args, **kwargs)) as model:
                model.cache.direct_cache_bytes = 800
                original = model._run_layers
                def call(*a, **kw):
                    model.cache.direct_cache_bytes += 19
                    return original(*a, **kw)
                model._run_layers = call
                yield model

        metrics = {}
        kw = dict(self.kw, swap=replace(self.kw["swap"], ram_cache_gb=.25))
        sampler.sample(**kw, session=SimpleNamespace(open=open_model), metrics=metrics)
        self.assertEqual(metrics["direct_cache_bytes"], 19 * kw["steps"])
        self.assertEqual(metrics["prior_direct_cache_bytes"], 800)

    def test_bulk_metrics_created_during_first_layer_and_reused(self):
        from contextlib import contextmanager, closing
        from types import SimpleNamespace
        from dataclasses import replace

        @contextmanager
        def open_model(*args, **kwargs):
            with closing(stream.StreamingTransformer(*args, **kwargs)) as model:
                def counters(n):
                    from backend.t8_bulk import BulkCache
                    cache = BulkCache()
                    cache.transferred, cache.physical, cache.hits = 13*n, 17*n, n
                    return cache
                model.cache.bulk = counters(12) if warm else None
                previous = model._run_layers

                def call(*a, **kw):
                    if model.cache.bulk is None:
                        model.cache.bulk = counters(0)
                    model.cache.bulk.transferred += 13
                    model.cache.bulk.physical += 17
                    model.cache.bulk.hits += 1
                    return previous(*a, **kw)
                model._run_layers = call
                yield model

        kw = dict(self.kw, steps=3, swap=replace(self.kw["swap"], ram_cache_gb=.25))
        for warm in (False, True):
            with self.subTest(warm=warm):
                observed = {}
                sampler.sample(**kw, session=SimpleNamespace(open=open_model), metrics=observed)
                self.assertEqual(observed["bulk_cache_bytes"], 39)
                self.assertEqual(observed["bulk_disk_bytes"], 51)
                self.assertEqual(observed["bulk_cache_hits"], 3)

    def test_manual_seeds_share_layers_without_changing_each_noise_stream(self):
        from backend.t8_sequence import Shots
        from backend.t8_shot_steps import StepPlan
        shots = Shots().append(self.kw["text"], self.kw["references"]).append(torch.randn(9,5120))
        shots = shots.with_seeds("997, 4017")
        shared = dict(self.kw, text=shots, references=None, steps=5)
        for mode in ("full", "time_quality"):
            metrics = {}
            with patch.object(stream, "run_layer", wraps=stream.run_layer) as layer:
                arrays = sampler.sample(**shared, variants=2, acceleration=mode, metrics=metrics)
                self.assertEqual(layer.call_count, 2 * metrics["full_passes"])
            self.assertEqual(metrics["seeds"], [997,4017])
            for i, (text, refs) in enumerate(shots.items):
                kw = dict(shared, text=text, references=refs, seed=shots.assigned[i])
                separate = sampler.sample(**kw, acceleration=mode)
                for values, single in zip(arrays, separate, strict=True):
                    torch.testing.assert_close(values[i], single, rtol=.03, atol=.035)
        plan, group = StepPlan.build(shots, "3, 5", "compare")
        metrics = {}
        kwargs = dict(shared, text=group, variants=4, shot_plan=plan, metrics=metrics)
        sampler.sample(**kwargs)
        self.assertEqual(metrics["seeds"], [997,997,4017,4017])

    def test_different_prompts_and_reference_lengths_share_io(self):
        from backend.t8_sequence import Shots
        shots = Shots().append(self.kw["text"], self.kw["references"]).append(torch.randn(9,5120))
        shared = dict(self.kw, text=shots, references=None, steps=5)
        for mode in ("full", "time_quality"):
            metrics = {}
            with patch.object(stream, "run_layer", wraps=stream.run_layer) as layer:
                arrays = sampler.sample(**shared, variants=2, acceleration=mode, metrics=metrics)
                self.assertEqual(layer.call_count, 2 * metrics["full_passes"])
            self.assertEqual(metrics["reference_tokens"], [9, 0])
            self.assertEqual(metrics["seeds"], [112,113])
            for i, (text, refs) in enumerate(shots.items):
                kw = dict(shared, text=text, references=refs, seed=112+i)
                single = sampler.sample(**kw, acceleration=mode)
                for results, expected in zip(arrays, single):
                    torch.testing.assert_close(results[i], expected, rtol=.03, atol=.035)
        with self.assertRaises(ValueError):
            sampler.sample(**shared, variants=1)

    def test_mixed_steps_match_independent_grids_with_shrinking_batches(self):
        from backend.t8_sequence import Shots
        from backend.t8_shot_steps import StepPlan
        from backend.t8_perf import describe
        from dataclasses import replace
        shots = Shots().append(self.kw["text"], self.kw["references"]).append(torch.randn(9, 5120))
        source = shots.append(torch.randn(4, 5120))
        for layout, spec, original, frame in [
                ("per_shot", "5, 2, 4", source, self.kw["first_frame"]),
                ("compare", "3， 1, 4", shots, None),
                ("compare", "5 3", Shots(shots.items[:1]), self.kw["first_frame"])]:
            plan, expanded = StepPlan.build(original, spec, layout)
            n, passes = len(plan.steps), max(plan.steps)
            start = (1 << 64) - 1
            options = replace(self.kw["swap"], projection_policy="per_clip")
            kw = dict(self.kw, swap=options, text=expanded, references=None, steps=passes, seed=start,
                      first_frame=frame)
            metrics, calls = {}, []
            with (patch.object(stream, "run_layer", wraps=stream.run_layer) as layer,
                  patch.object(stream, "attend", wraps=stream.attend) as attention):
                results = sampler.sample(**kw, variants=n, shot_plan=plan, metrics=metrics,
                         progress=lambda i, total: calls.append((i, total)))
                self.assertEqual(layer.call_count, 2 * passes)
                self.assertEqual(attention.call_count, 2 * (sum(plan.steps) - n + len(original.items)))
                for call in attention.call_args_list:
                    self.assertEqual(call.kwargs["protected_prefix"], 4 if frame is not None else 0)
            self.assertEqual(calls, [(i, 2*passes) for i in range(1, 2*passes+1)])
            self.assertEqual(metrics["seeds"], [(start+j) % 2**64 for j in plan.sources])
            self.assertEqual(metrics["full_passes"], passes)
            self.assertEqual(metrics["shot_steps"], list(plan.steps))
            self.assertEqual(metrics["forecast_inputs"], 0)
            self.assertEqual(metrics["shots_active"], [sum(s>i for s in plan.steps) for i in range(passes)])
            self.assertEqual(metrics["shots_computed"][0], len(original.items))
            self.assertEqual(sum(metrics["shots_computed"]), metrics["shot_intervals"]-metrics["shared_first"])
            self.assertIn("完整采样", str(describe(metrics)))
            for j, (k, step) in enumerate(zip(plan.sources, plan.steps)):
                feature, refs = original.items[k]
                run = sampler.sample(**dict(kw, text=feature, references=refs, steps=step, seed=(start+k) % 2**64))
                for arr, expected in zip(results, run):
                    torch.testing.assert_close(arr[j], expected, rtol=.03, atol=.035)
                if frame is not None:
                    self.assertTrue(torch.equal(results[0][j, :, :1], frame))

    def test_staggered_trajectory_equivalence_with_reference_and_anchor(self):
        import os
        from backend.t8_sequence import Shots
        from backend.t8_shot_steps import StepPlan
        from dataclasses import replace
        shots = (Shots().append(self.kw["text"],self.kw["references"])
                 .append(torch.randn(4,5120)).append(torch.randn(6,5120)))
        options = replace(self.kw["swap"], projection_policy="per_clip", attention="dense")
        for layout in ("compare","per_shot"):
            plan, items = StepPlan.build(shots,"8,16,25",layout)
            kw = dict(self.kw, text=items, swap=options, references=None, steps=25, variants=len(items.items))
            plain = {}
            controls = sampler.sample(**kw, shot_plan=plan, metrics=plain)
            with patch.dict(os.environ,MAGI2_T8_STAGGER_SHOTS="1"):
                staggered = plan.dispatch(plain["tokens_per_clip"],"dense")
            metrics = {}
            with patch.object(stream, "run_layer", wraps=stream.run_layer) as layer:
                results = sampler.sample(**kw, shot_plan=staggered, metrics=metrics)
            self.assertEqual(layer.call_count,50)
            self.assertEqual(max(metrics["shots_computed"]),6 if layout=="compare" else 2)
            self.assertLess(metrics["peak_shot_tokens"],plain["peak_shot_tokens"])
            self.assertEqual(sum(metrics["shots_computed"]),sum(plain["shots_computed"]))
            self.assertTrue(torch.equal(results[0][:,:,:1], kw["first_frame"].expand(kw["variants"],-1,-1,-1,-1)))
            for j,n in enumerate(plan.steps):
                self.assertEqual([r[j] for r in metrics["shot_evaluations"] if r[j]],list(range(1,n+1)))
            for t,ref in zip(results,controls,strict=True):
                torch.testing.assert_close(t,ref,rtol=.03,atol=.035)

    def test_variable_size_grids_with_independent_references(self):
        import os
        from dataclasses import replace
        from backend.t8_sequence import Shots
        from backend.t8_shot_steps import StepPlan
        from backend.t8_perf import describe
        source = (Shots().append(self.kw["text"], self.kw["references"])
                  .append(torch.randn(9,5120)).append(torch.randn(2,5120)))
        options = replace(self.kw["swap"], projection_policy="per_clip", attention="dense")
        for layout,spec in [('per_shot','2,4,6'),('compare','3,1,4')]:
            plan,shots=StepPlan.build(source,spec,layout)
            plan,w,h=plan.spatial('48x32, -, 32x64',32,32)
            t,a=sampler.lengths(self.kw["seconds"],self.kw["fps"])
            tokens=plan.lengths(shots,t,a,w,h)
            with patch.dict(os.environ,MAGI2_T8_STAGGER_SHOTS="1"):
                plan=plan.dispatch(tokens,'dense')
            kwargs=dict(self.kw,swap=options,first_frame=None,steps=max(plan.steps),
                        text=shots, references=None, variants=len(shots.items),shot_plan=plan)
            with self.assertRaises(ValueError):
                sampler.sample(**dict(kwargs,first_frame=self.kw["first_frame"]))
            stats={}
            with (patch.object(stream,'run_layer',wraps=stream.run_layer)as layer,
                  patch.object(stream,'attend',wraps=stream.attend)as attend):
                video,audio=sampler.sample(**kwargs,metrics=stats)
            self.assertEqual(layer.call_count,2*max(plan.steps))
            self.assertEqual(len(video),len(audio))
            self.assertEqual(stats["tokens_per_clip"],tokens)
            self.assertEqual(stats["shot_sizes"],[list(q)for q in plan.sizes])
            self.assertIn("32×64",str(describe(stats)))
            expected=[]
            for i in range(max(plan.steps)):
                _,work,_=plan.schedule(i)
                expected.extend([(tokens[j],t*plan.sizes[j][0]*plan.sizes[j][1]//256)for j in work]*2)
            self.assertEqual([(r.args[4],r.args[5])for r in attend.call_args_list],expected)
            for j,(k,(w,h),s) in enumerate(zip(plan.sources,plan.sizes,plan.steps,strict=True)):
                feature,refs=source.items[k]
                kw=dict(self.kw,width=w,height=h,swap=options,first_frame=None,steps=s,
                        references=refs,text=feature,seed=self.kw['seed']+k)
                ref=sampler.sample(**kw)
                self.assertEqual(tuple(video[j].shape),(48,t,h//16,w//16))
                for x,y in zip((video[j],audio[j]),ref,strict=True):
                    torch.testing.assert_close(x,y,rtol=.03,atol=.035)

    def test_independent_grouped_clocks(self):
        from dataclasses import replace
        from backend.t8_sequence import Shots
        from backend.t8_shot_steps import StepPlan
        from backend.t8_perf import describe
        from backend.t8_time import plan as groups
        shots = Shots().append(self.kw["text"],self.kw["references"]).append(torch.randn(9,5120))
        swap = replace(self.kw["swap"],projection_policy="per_clip")
        source = shots.append(torch.randn(2,5120))
        for layout,items,sizes,frame,modes in [
            ("per_shot",source,"48x32, -, 32x64",None,"full, time_fidelity, time_quality"),
            ("compare",shots,"",self.kw["first_frame"],"time_fast, full, time_feedback")]:
            plan,expanded = StepPlan.build(items,"8, 16, 25",layout)
            plan,w,h = plan.profiles(modes,layout).spatial(sizes,32,32)
            t,a = sampler.lengths(self.kw["seconds"],self.kw["fps"])
            tokens = plan.lengths(expanded,t,a,w,h)
            plan = plan.dispatch(tokens,swap.attention)
            stats,progress = {},[]
            args = dict(self.kw,swap=swap,variants=len(expanded.items),text=expanded,steps=25,
                        first_frame=frame,references=None,shot_plan=plan,metrics=stats)
            with (patch.object(stream,"run_layer",wraps=stream.run_layer) as layer,
                  patch.object(stream,"attend",wraps=stream.attend) as att):
                x,y = sampler.sample(**args,progress=lambda *p:progress.append(p))
            packs = [groups(m,n,1)for m,n in zip(plan.modes,plan.steps)]
            scans = max(map(len,packs))
            self.assertEqual(stats["forecast_inputs"],sum(plan.steps)-sum(map(len,packs)))
            self.assertEqual(stats["full_passes"],scans)
            self.assertIn("输入来自预测",describe(stats))
            self.assertEqual(layer.call_count,scans*2)
            self.assertEqual(att.call_count,2*(sum(plan.steps)-len(plan.steps)+len(items.items)))
            self.assertEqual(progress,[(i,2*scans) for i in range(1,2*scans+1)])
            for j,(n,m,k)in enumerate(zip(plan.steps,plan.modes,plan.sources,strict=True)):
                feature,refs = items.items[k]
                width,height = plan.sizes[j] if plan.sizes else (w,h)
                ref = sampler.sample(**dict(self.kw,swap=swap,seed=self.kw["seed"]+k,text=feature,
                    references=refs,steps=n,acceleration=m,width=width,height=height,first_frame=frame))
                for got,expected in zip((x[j],y[j]),ref,strict=True):
                    torch.testing.assert_close(got,expected,rtol=.03,atol=.035)

    def test_compare_same_step_count(self):
        from dataclasses import replace
        from backend.t8_sequence import Shots
        from backend.t8_shot_steps import StepPlan
        from backend.t8_perf import describe
        shots = Shots().append(self.kw["text"],self.kw["references"]).append(torch.randn(4,5120))
        swap = replace(self.kw["swap"],projection_policy="per_clip")
        for numbers,modes,size in [('8 8','full time_fidelity',''),
                                   ('8 8','time_feedback time_fast',''),
                                   ('16 16 16','time_fidelity full time_feedback','32x32,48x32')]:
            p,items=StepPlan.build(shots,numbers,'compare',shot_profiles=modes)
            p,w,h=p.spatial(size,32,32)
            t,a=sampler.lengths(self.kw['seconds'],self.kw['fps'])
            p=p.dispatch(p.lengths(items,t,a,w,h),swap.attention)
            stats={}
            frame=None if size else self.kw['first_frame']
            args=dict(self.kw,swap=swap,text=items,steps=max(p.steps),variants=len(p.steps),
                shot_plan=p,metrics=stats,first_frame=frame,references=None)
            with patch.object(stream,'attend',wraps=stream.attend)as attend:
                video,audio=sampler.sample(**args)
            self.assertEqual(stats['shot_unique_calls']*2,attend.call_count)
            self.assertIn('相同输入',describe(stats))
            for j,source in enumerate(p.sources):
                text,refs=shots.items[source]
                width,height=p.sizes[j]if p.sizes else(w,h)
                ref=sampler.sample(**dict(self.kw,swap=swap,text=text,references=refs,steps=p.steps[j],
                    acceleration=p.modes[j],first_frame=frame,seed=self.kw['seed']+source,width=width,height=height))
                for got,want in zip([video[j],audio[j]],ref,strict=True):
                    torch.testing.assert_close(got,want,rtol=.03,atol=.035)

    @torch.inference_mode()
    def test_exact_paired_round_replay(self):
        import hashlib
        from dataclasses import replace
        from backend.t8_step_cache import Predictions
        from backend.t8_shot_steps import StepPlan
        from backend.t8_perf import describe
        from backend.t8_sequence import Shots
        swap=replace(self.kw['swap'],int4_kernel='aligned',projection_policy='per_clip')
        source=Shots().append(self.kw['text'],self.kw['references']).append(torch.randn(9,5120))
        def render(mode,entries=None,*,steps=16,sizes='',seed=112,shots=source):
            p,expanded=StepPlan.build(shots,f'{steps},{steps}','per_shot',shot_profiles=mode)
            p,w,h=p.spatial(sizes,32,32)
            t,a=sampler.lengths(self.kw['seconds'],self.kw['fps'])
            p=p.dispatch(p.lengths(expanded,t,a,w,h),swap.attention)
            rec,progress={},[]
            cache=Predictions(hashlib.sha256(),entries or {},2**20)
            kw=dict(self.kw,swap=swap,text=expanded,variants=2,steps=steps,seed=seed,
                    first_frame=None if sizes else self.kw['first_frame'],references=None,
                    shot_plan=p,step_cache=cache,metrics=rec,progress=lambda i,n:progress.append((i,n)))
            with patch.object(stream,'run_layer',wraps=stream.run_layer)as calls:
                result=sampler.sample(**kw)
                self.assertEqual(calls.call_count,rec['full_passes']*2)
            self.assertEqual(cache.count,rec['planned_passes'])
            self.assertEqual(rec['reused_passes'],cache.hits)
            self.assertEqual(rec['full_passes']+len(cache.hits),cache.count)
            self.assertEqual(progress[-1],(cache.count*2,cache.count*2))
            if cache.hits:self.assertIn('整批输入缓存',describe(rec))
            bank,used=cache.retain(2**20)
            self.assertTrue(0<used<=2**20)
            return bank,cache.hits,result
        for sizes in ('','48x32, 32x64'):
            entries,first,expected=render('full',sizes=sizes)
            self.assertFalse(first)
            second,hits,fast=render('time_fidelity',entries,sizes=sizes)
            self.assertEqual(hits,list(range(1,9)))
            _,_,control=render('time_fidelity',sizes=sizes)
            _,again,actual=render('full',second,sizes=sizes)
            self.assertEqual(again,list(range(1,17)))
            for x,y in [(fast,control),(actual,expected)]:
                for g,h in zip(x,y,strict=True):
                    for a,b in zip(g,h,strict=True):
                        self.assertTrue(torch.equal(a,b))
        keys,_,_=render('time_fidelity')
        self.assertEqual(render('full',keys)[1],list(range(1,9)))
        self.assertEqual(render('full',keys,steps=8)[1],[1])
        self.assertEqual(render('full',keys,steps=8,seed=113)[1],[])
        changed=Shots().append(self.kw['text'],self.kw['references']).append(torch.ones(9,5120))
        self.assertEqual(render('full',keys,steps=8,shots=changed)[1],[])

    def test_mixed_grid_isolation(self):
        from backend.t8_sequence import Shots
        from backend.t8_shot_steps import StepPlan
        plan, group = StepPlan.build(Shots().append(self.kw['text']).append(torch.randn(2,5120)), "2, 4", "per_shot")
        kw = dict(self.kw, text=group, references=None, steps=4, variants=2, shot_plan=plan)
        expected = sampler.sample(**kw)
        changed = Shots().append(torch.randn_like(self.kw['text'])).append(group.items[1][0])
        variant = sampler.sample(**dict(kw, text=changed))
        for x, y in zip(expected, variant):
            self.assertFalse(torch.equal(x[0], y[0]))
            torch.testing.assert_close(x[1], y[1], atol=0, rtol=0)
        with self.assertRaises(ValueError):
            sampler.sample(**kw, acceleration='time_quality')
        with self.assertRaises(ValueError):
            sampler.sample(**dict(kw, steps=3))
        with self.assertRaises(ValueError):
            sampler.sample(**dict(kw, shot_plan=StepPlan((2,4),(0,0))))

    def test_distinct_audio_and_video_clocks_in_one_scan(self):
        cfg = sampler.config()
        refs = sampler._prepare_refs(self.kw["references"], self.root, "cpu")
        seq = sampler.Sequence(cfg.evaluation_config.data_proxy_config, grid=(2, 2, 2), fps=12.5,
                               stride=4, audio_len=9, text=self.kw["text"], refs=refs, device="cpu")
        vt = torch.tensor([[0., .91], [0., .65], [0., .50]])
        at = torch.tensor([.78, .43, .30])
        v, a = torch.randn(3, 48, 2, 2, 2), torch.randn(3, 9, 64)
        features = seq._time_features(3, vt, at).view(3, seq.total, -1)
        for i in range(3):
            ref = seq._time_features(1, vt[i], float(at[i]))
            torch.testing.assert_close(features[i], ref, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            seq._time_features(3, vt, .3)
        with self.assertRaises(ValueError):
            seq._time_features(3, vt[0, :1], .3)
        layers = []
        model = stream.StreamingTransformer(self.root, self.kw["swap"], "cpu", lambda: layers.append(1),
                                            lambda: None, cfg.arch_config)
        try:
            model.bind_sequence(seq, 3)
            batched = seq.forward_many(model, v, vt, a, at)
            self.assertEqual(len(layers), 2)
            model.bind_sequence(seq, 1)
            for i in range(3):
                separate = seq.forward(model, v[i], vt[i], a[i], float(at[i]))
                for full, single in zip(batched, separate):
                    torch.testing.assert_close(full[i], single, rtol=.025, atol=.025)
        finally:
            model.close()

    def test_protected_first_frame_per_segment(self):
        for variants in (1, 2):
            for frame in (self.kw["first_frame"], None):
                with patch.object(stream, "attend", wraps=stream.attend) as attention:
                    sampler.sample(**dict(self.kw, first_frame=frame), variants=variants)
                self.assertEqual(attention.call_count, 6 * variants)
                for call in attention.call_args_list:
                    self.assertEqual(call.kwargs["protected_prefix"], 4 if frame is not None else 0)
                    self.assertEqual(call.args[5], 8)

    def test_isolation_with_one_seed_perturbed(self):
        first = sampler.sample(**self.kw, variants=2)
        noise = sampler._noise

        def change_one(shape, seed, kind, device):
            return noise(shape, 225 if seed == 113 else seed, kind, device)

        with patch.object(sampler, "_noise", side_effect=change_one):
            second = sampler.sample(**self.kw, variants=2)
        for a, b in zip(first, second):
            torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)
            self.assertFalse(torch.equal(a[1], b[1]))

    def test_no_stale_prompt_or_rotary_state(self):
        inputs = self.kw
        with patch.object(stream.StreamingTransformer, "bind_sequence", lambda *a: None):
            original = sampler.sample(**inputs)
        for cached, uncached in zip(sampler.sample(**inputs), original):
            torch.testing.assert_close(cached, uncached, atol=0, rtol=0)

    def test_interruption(self):
        with self.assertRaises(InterruptedError):
            sampler.sample(**self.kw, interrupt=lambda: (_ for _ in ()).throw(InterruptedError()))

    def test_parallel_clocks_count_real_sweeps_and_keep_seeds_separate(self):
        for mode, nums in (("time_quality", [1,1,2,3,1]), ("time_fast", [1,1,3,3]),
                           ("time_feedback", [1,1,3,3]),
                           ("time_fidelity", [1,1,1,1,3,1])):
            settings = dict(self.kw,steps=8,acceleration=mode)
            calls, stats = [], {}
            with patch.object(stream, "run_layer", wraps=stream.run_layer) as layer:
                video,audio = sampler.sample(**settings,variants=2,metrics=stats,
                                             progress=lambda n,total:calls.append((n,total)))
                self.assertEqual(layer.call_count,len(nums)*2)
            self.assertEqual(stats["full_passes"],len(nums))
            self.assertEqual(stats["time_groups"],nums)
            self.assertEqual(stats["forecast_inputs"],8-len(nums))
            self.assertEqual(stats["evaluated_steps"],list(range(1,9)))
            self.assertEqual(stats["dense_calls"],32)
            self.assertEqual(calls[-1],(16,16))
            self.assertEqual(len(calls),len(nums)*2)
            for i in range(2):
                v,a = sampler.sample(**dict(settings,seed=settings["seed"]+i))
                torch.testing.assert_close(video[i], v, rtol=.025, atol=.025)
                torch.testing.assert_close(audio[i], a, rtol=.025, atol=.025)
                self.assertTrue(torch.equal(video[i,:,:1],settings["first_frame"]))

    def test_short_clock_schedule_equals_full(self):
        regular = sampler.sample(**self.kw)
        pred = sampler.sample(**self.kw,acceleration="time_fast")
        for x,y in zip(regular,pred):
            torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_full_euler_checkpoint_and_fingerprint(self):
        import os
        saved = self.root / "checkpoints"
        expected = sampler.sample(**self.kw)
        def progress(done, total):
            if done > 2:
                raise InterruptedError()
        with patch.dict(os.environ, MAGI2_T8_RESUME_DIR=str(saved)):
            with self.assertRaises(InterruptedError):
                sampler.sample(**self.kw, progress=progress, metrics={})
            self.assertEqual(len(list(saved.glob("*.safetensors"))),1)
            metrics = {}
            sampler.sample(**dict(self.kw,seed=99),metrics=metrics)
            self.assertEqual(metrics["resumed_steps"],0)
            restarted = sampler.sample(**self.kw, metrics=metrics)
            self.assertEqual(metrics["resumed_steps"],1)
            self.assertEqual(metrics["evaluated_steps"],[1,2,3])
            self.assertEqual(metrics["dense_calls"],6)
            self.assertFalse(list(saved.iterdir()))
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(restarted,expected)))

    def test_disallow_invalid_choices(self):
        for addition in (dict(variants=13), dict(variants=0), dict(acceleration="bad")):
            with self.assertRaises(ValueError):
                sampler.sample(**self.kw, **addition)

    def test_preview_refresh_and_drift_guards(self):
        for mode in ("adaptive", "draft"):
            solver = VelocityHistory(mode, 16)
            for i in range(16):
                times = (1-i/16, 1-i/17)
                if solver.predict(i, times) is None:
                    solver.update(i, times, (torch.ones(2, 6), torch.ones(2, 5)))
            self.assertLess(len(solver.evaluated), 16)
            self.assertEqual(solver.evaluated[:2], [1, 2])
            self.assertEqual(solver.evaluated[-1], 16)
            solver = VelocityHistory(mode, 16)
            for i in range(16):
                times = (1-i/16, 1-i/17)
                self.assertIsNone(solver.predict(i, times))
                solver.update(i, times, (torch.ones(2, 1), torch.tensor([[1.], [(-1.)**i]])))


if __name__ == "__main__":
    unittest.main()
