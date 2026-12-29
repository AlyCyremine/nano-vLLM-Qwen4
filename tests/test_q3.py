"""Q3 offline checks without the GPU bridge. See qwen4_q3.py for native tests."""
from pathlib import Path
import unittest

import torch

from nanovllm.layers.qwen4_moe import route
from nanovllm.weights.manifest import PLE, WeightStore, placement

MODEL = Path(__file__).resolve().parents[2]/"models/Qwen4-35B-A3B/GSQ-RCO-IQ3_XXS-Q8_0"


class Q3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = WeightStore(MODEL, rehash=False)
        cls.addClassCleanup(cls.store.close)

    def test_prefill(self):
        store = self.store
        for name, n, stride in ((PLE,2048,136),("token_embd.weight",128,4096)):
            ids = [(i*17)%71 for i in range(n)]
            ids[-1] = store.tensors[name].dims[1]-1
            before = store.read_bytes
            data = store.lookup(name,ids)
            self.assertEqual(store.read_bytes-before,len(set(ids))*stride)
            self.assertEqual(len(data),n*stride)
            for i in (0,1,16,71,n-1):
                self.assertEqual(data[i*stride:(i+1)*stride],store.rows(name,ids[i]))
            with self.assertRaises(ValueError):
                store.lookup(name,ids+[0])

    def test_bad_indices(self):
        for ids in ([],[False],[1,1.0],["1"]):
            with self.assertRaises(ValueError):
                self.store.lookup(PLE,ids)
        for i in (-1,160003584):
            with self.assertRaises(IndexError):
                self.store.lookup(PLE,[i])

    def test_matrix_partition(self):
        ts = [t for t in self.store.tensors.values() if placement(t.name)=="cuda"]
        quant = [t for t in ts if t.type not in (0,30)]
        self.assertEqual(len(quant),361)
        self.assertTrue(all(len(t.dims)==2 for t in quant))
        self.assertEqual(sum(len(t.dims)==1 for t in ts),254)
        self.assertEqual(sum(len(t.dims)==2 and t.type in (0,30) for t in ts),145)

    def test_near_boundary(self):
        w = torch.arange(256,dtype=torch.float32).view(-1,1)/256
        w[247] = w[248]-1e-6
        logits, ids, p = route(torch.ones(1,1),w)
        self.assertEqual(ids.tolist()[0],list(range(255,247,-1)))
        torch.testing.assert_close(p,logits[:,248:].flip(1).softmax(1))
        self.assertEqual(ids.dtype,torch.int32)
        self.assertEqual(p.dtype,torch.float32)

    def test_batch_equivalence(self):
        gen = torch.Generator().manual_seed(13)
        w = torch.randn(256,128,generator=gen)
        x = torch.randn(128,128,generator=gen)
        _,ids,p = route(x,w)
        torch.testing.assert_close(p.sum(1),torch.ones(128))
        for i in (0,37,127):
            _,single,probs = route(x[i:i+1],w)
            torch.testing.assert_close(ids[i],single[0])
            torch.testing.assert_close(p[i],probs[0],atol=1e-5,rtol=1e-4)


if __name__=="__main__":
    unittest.main()
