"""Check native 16/20 fps timing and the full-key endpoint policy without weights."""
from contextlib import nullcontext
import math
import unittest
from unittest.mock import patch

import torch

from backend import t8_advanced as adv, t8_attention as attn, t8_refine as refine
from backend.sampler import lengths
from backend.t8_comfy_io import split
from backend.t8_rate import target, timing, visible


class Pair:
    is_nested = True
    t8_report = "test"
    def __init__(self, coords):
        self.coords = coords
    def unbind(self):
        return self.coords


class ClockTests(unittest.TestCase):
    def test_group_lengths(self):
        self.assertEqual(target(5.), 100)
        for fps in (16., 20.):
            for seconds in (.01, .25, .251, 1.0625, 1.07, 1.275, 1.28125, 2., 3.1, 4.999, 5., 10., 29.999, 30.):
                with self.subTest(fps=fps, seconds=seconds):
                    t, a = lengths(seconds, fps)
                    raw = 4*(t-1)+1
                    count = max(1, math.floor(fps*seconds+.5))
                    self.assertEqual(target(seconds, fps), count)
                    self.assertLessEqual(count, raw)
                    self.assertEqual(visible(fps, raw, [count]), count)
                    self.assertEqual(a, math.ceil(44100*(raw/fps)/1024))
                    self.assertEqual(timing(fps, "stats", seconds), (fps, "stats", count))
        for fps, duration, t in [(16.,5.,21), (16.,10.,41), (20.,5.,26), (20.,10.,51)]:
            self.assertEqual(lengths(duration, fps)[0], t)
        for fps in (12.5,25.):
            self.assertEqual(timing(fps,"stats",4.),(fps,"stats"))
            self.assertEqual(visible(fps,50,[]),50)

    def test_invalid_timings(self):
        for bad in [0,-.1,math.inf,math.nan,30.01]:
            with self.assertRaises(ValueError):
                target(bad)
        for fps,extra in ((16,[]),(16,[96]),(16,[102]),(16,[True]),(16,[99.]),
                          (20,[]),(20,[0]),(20,[96]),(20,[102]),(20,[True]),(20,[99.]),
                          (20,[100,100]),(25,[100]),(12.5,[100]),(15,[]),(22.5,[])):
            with self.subTest(fps=fps,extra=extra), self.assertRaises(ValueError):
                visible(fps,101,extra)
        for bad in (15.,17.5,22.5):
            with self.assertRaises(ValueError):
                lengths(5.,bad)
            with self.assertRaises(ValueError):
                timing(bad, "stats", 5.)

    def test_split_and_advanced(self):
        for rate, seconds in ((16, 5), (16, 10), (20, 5), (20, 10)):
            n = rate*seconds
            spec = adv.Layout(32,32,seconds,float(rate))
            pair = Pair([torch.zeros(x) for x in spec.shapes()])
            source = {"t8_magi2_layout":spec,"samples":pair}
            samples,report = adv.unpack(source,"stats")
            self.assertEqual(report,"test")
            self.assertEqual(samples[2:],(float(rate),"stats",n))
            vs,vd,aus,ad,fps = split(samples,"v","a",256,lambda _:("cpu",lambda:None))
            self.assertEqual((vd.frames,vd.visible,ad.length,fps),(n+1,n,44100*seconds,float(rate)))
            pixels = torch.rand(n+1,32,32,3)
            sound = torch.rand(1,2,ad.n*1024)
            with (patch("backend.t8_vae_session.borrow",side_effect=lambda *a:nullcontext({})),
                  patch("backend.media.decode_video",return_value=pixels),
                  patch("backend.media.decode_audio",return_value={"sample_rate":44100,"waveform":sound})):
                self.assertTrue(torch.equal(vd.decode(vs["samples"])[0],pixels[:n]))
                self.assertTrue(torch.equal(ad.decode(aus["samples"]),sound[:,:,:ad.length].transpose(1,2)))
            _,padded,_,_ = refine.prepare(samples,pixels[:n],source,torch.linspace(1.,0.,9),2)
            self.assertEqual(len(padded),n+1)
            self.assertTrue(torch.equal(pixels[:n],padded[:n]))
            self.assertTrue(torch.equal(padded[n],pixels[n-1]))
            with self.assertRaises(ValueError):
                refine.prepare((*samples[:4],n-1),pixels[:n],source,torch.linspace(1.,0.,9),2)
            with self.assertRaises(ValueError):
                other_rate = 20. if rate == 16 else 16.
                refine.prepare((*samples[:2],other_rate,*samples[3:]),pixels[:n],source,torch.linspace(1.,0.,9),2)


class AttentionTests(unittest.TestCase):
    def test_schedule_for_both_thresholds(self):
        for mode in attn.LINKED:
            for total in (1,2,8,10,16,25):
                history = []
                for i in range(total):
                    with attn.diffusion_step(i,total):
                        history += [attn.staged_attention(mode,83000,81090,0)] * 40
                self.assertEqual(history.count(mode),max(total-2,0)*40)
                self.assertEqual(history.count("sage_fine"),min(total,2)*40)
                self.assertEqual(attn.staged_attention(mode,83000,81090,0),"sage_fine")

    def test_conditions_and_nested_context(self):
        pick = lambda *dims:attn.staged_attention("sage_sol",*dims)
        with attn.diffusion_step(1,8):
            self.assertEqual(pick(5000,4500,404),"sage_sol")
            for dims in ((5000,4500,405),(5000,5001,0),(60000,9000,0),(5000,4500,-1)):
                self.assertEqual(pick(*dims),"sage_fine")
            for index,total,width in [(1,None,1),(6,8,2),(7,8,1),(1,8,0),(-1,8,1)]:
                with attn.diffusion_step(index,total,width):
                    self.assertEqual(pick(6000,5500,100),"sage_fine")
            self.assertEqual(pick(6000,5500,100),"sage_sol")
        for name in attn.MODES.keys()-attn.LINKED.keys():
            self.assertEqual(attn.staged_attention(name,41600,41340,0),name)

    def test_cpu_fallback_has_no_recursive_cycle(self):
        q = torch.zeros(17,4,128)
        stats = {}
        with attn.profile_attention(stats,"sage_sol"), attn.diffusion_step(4,8):
            r = attn.attend(q,q,q,None,83777,81090,"sage_sol",lambda *a,**k:q)
        self.assertIs(r,q)
        self.assertEqual(stats["dense_calls"],1)
        self.assertEqual(stats["sage_fine_calls"]+stats["sol_calls"],0)
