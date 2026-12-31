import unittest
import random
import os
from unittest.mock import patch
from backend.t8_gather import read_windows, runs
from backend.t8_hot_rows import Rows,choose,intervals,row_budget,GATE,DOWN,STRIDE


class TestRows(unittest.TestCase):
    def test_background_fill_waits_for_publication_and_overlap(self):
        from backend.t8_hot_rows import FillQueue
        from concurrent.futures import ThreadPoolExecutor
        stride=4096
        source=memoryview(os.urandom(stride*4))
        rows=Rows([0,2,3],[0],"A",strides=[stride])
        q=FillQueue()
        with ThreadPoolExecutor(max_workers=2) as pool:
            job=rows.plan("A",0,0,4,stride,None)
            self.assertEqual(job.complete(source,defer=True),(3*stride,0))
            q.submit(pool,0,job,source)
            q.fence(1,(rows,4))
            self.assertEqual(rows.saved[stride],set())
            q.fence(1,(rows,3))
            self.assertEqual(rows.saved[stride],{0,2,3})
            q.drain()
        again=rows.plan("A",0,0,4,stride,None)
        result=bytearray(len(source))
        again.complete(memoryview(result))
        self.assertEqual(result[:stride],source[:stride])
        self.assertEqual(result[2*stride:],source[2*stride:])
        self.assertEqual(result[stride:2*stride],bytes(stride))

    def test_failed_fills_stay_misses_and_reused_slots_wait(self):
        from backend.t8_hot_rows import FillQueue
        from concurrent.futures import ThreadPoolExecutor
        rows=Rows([0,1],[0],"id",strides=[4096])
        job=rows.plan("id",0,0,2,4096,None)
        q=FillQueue()
        with ThreadPoolExecutor(max_workers=1) as pool:
            q.submit(pool,0,job,memoryview(b'bad'))
            with self.assertLogs("backend.t8_hot_rows",level="WARNING"):
                q.fence(0,None)
            self.assertFalse(rows.saved[4096])
            second=rows.plan("id",0,0,2,4096,None)
            self.assertEqual(second.new,job.new)
            src=memoryview(os.urandom(8192))
            q.submit(pool,0,second,src)
            q.drain()
        self.assertEqual(rows.saved[4096],{0,1})
        self.assertEqual(rows.buffers[4096].numpy().tobytes(),src.tobytes())

    def test_capacity_and_layer_balance(self):
        entries = [(2,f"layer.{i}.W_gate_up.weight",4096*GATE) for i in range(3)]
        entries += [(0,"dense",3*STRIDE),(1,"scale",STRIDE)]
        self.assertEqual(row_budget(entries,set(),13*STRIDE),3)
        self.assertEqual(row_budget(entries,{"dense"},13*STRIDE),4)
        self.assertEqual(row_budget(entries,set(),STRIDE),0)
        s = [(0,1,5,[15,0,11,1],0,27),(1,8,11,[8,0,18],0,26)]
        self.assertEqual(choose(s,3),[1,3,10])
        self.assertEqual(choose(s,10),[1,3,4,8,10])
        self.assertEqual(list(intervals([(1,3),(2,4),(3,5),(6,7),(7,9)])),
                         [(1,3,3),(6,7,1),(7,9,1)])

    def test_sparse_sector_overlap_for_mixed_hits(self):
        random.seed(115)
        for lead in [0,8,2392,4095]:
            stride=2*4096
            origin = os.urandom(64*stride+4096)
            selected=[1,3,5,6,9,10,11,29,38,50,60]
            rows=Rows(selected,[lead],"stat",strides=[stride])
            for first in [0,0,1,5,19,5,13]:
                n=32
                body=n*stride
                total=body+4096*bool(lead)
                occupied=[random.choice([0,1,1]) for i in range(n)]
                active=runs(occupied)
                pending=rows.plan("stat",first*stride+lead,first,n,stride,active)
                missing=pending.missing if pending else active
                slab=bytearray(total)
                for d,b,p in ([] if missing is False else read_windows(0,total,first*stride,lead,body,missing)):
                    slab[d:d+b]=origin[p:p+b]
                if pending:pending.complete(memoryview(slab)[lead:lead+body])
                for i,keep in enumerate(occupied):
                    if keep:
                        a=lead+i*stride;b=lead+(first+i)*stride
                        self.assertEqual(slab[a:a+stride],origin[b:b+stride])
            self.assertIsNone(rows.plan("other",lead,0,32,stride,None))
            self.assertIsNone(rows.plan("stat",lead+1,0,32,stride,None))

    def test_threaded_copies_match_and_retire_before_errors(self):
        from concurrent.futures import ThreadPoolExecutor
        from backend import t8_hot_rows as hot
        stride,count = 8192,96
        source = os.urandom(stride*count)
        with ThreadPoolExecutor(3) as pool, patch.object(hot,"PARALLEL",65536):
            rows = Rows([i for i in range(count) if i%7],[0],"id",strides=[stride])
            job = rows.plan("id",0,0,count,stride,None)
            self.assertEqual(job.complete(memoryview(bytearray(source)),pool=pool,workers=3)[1],0)
            for middle in (False,True):
                hit = rows.plan("id",0,0,count,stride,None)
                target = bytearray(stride*count)
                if middle:
                    hit.copy_middle(memoryview(target))
                hit.complete(memoryview(target),middle=middle,pool=pool,workers=3)
                for i in range(count):
                    want = source[i*stride:(i+1)*stride] if i%7 else bytes(stride)
                    self.assertEqual(target[i*stride:(i+1)*stride],want)
            # A read-only destination fails in the workers. No row is published.
            broken = Rows(range(count),[0],"id",strides=[stride])
            job = broken.plan("id",0,0,count,stride,None)
            with patch.object(broken,"view",return_value=memoryview(bytes(stride*count))):
                with self.assertRaises(ValueError):
                    job.complete(memoryview(bytearray(source)),pool=pool,workers=3)
            self.assertFalse(any(broken.saved.values()))

    def test_all_hits_need_no_disk(self):
        rows=Rows([0,1],[8],"id",strides=[4096])
        buf=bytearray(os.urandom(8192))
        job=rows.plan("id",8,0,2,4096,None)
        self.assertEqual(job.complete(memoryview(buf)),(8192,0))
        again=rows.plan("id",8,0,2,4096,None)
        self.assertIs(again.missing,False)
        target=bytearray(8192)
        self.assertEqual(again.complete(memoryview(target)),(0,8192))
        self.assertEqual(target,buf)
