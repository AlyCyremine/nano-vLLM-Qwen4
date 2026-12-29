"""Offline tests. Failure injection uses synthetic data or private copies of JSON only."""
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from nanovllm.engine.memory_plan import MemoryPlan, MIB
from nanovllm.weights.gguf import Tensor, parse, validate_directory
from nanovllm.weights.manifest import WeightStore, PLE, verify_file, layout

MODEL = Path(__file__).resolve().parents[2] / "models/Qwen4-35B-A3B/GSQ-RCO-IQ3_XXS-Q8_0"


class DirectoryTests(unittest.TestCase):
    def test_synthetic(self):
        h = struct.pack("<4sIQQQ1sIQIQ", b"GGUF", 3, 1, 0, 1, b"x", 1, 32, 8, 0)
        h = h.ljust(64, b"\x00")
        self.assertEqual(parse(h, 98, 0)[1][0].size, 34)
        for bad in (b"GGUF"+bytes(60), h[:12], h[:40], h[:50], h+bytes(32)):
            with self.assertRaises(ValueError):
                parse(bad, 98, 0)

    def test_ranges(self):
        x = Tensor("x", (32,), 8, 0, 0)
        for y in (Tensor("x", (32,), 8, 64, 0), Tensor("y", (32,), 8, 32, 0),
                  Tensor("y", (32,), 8, 65, 0), Tensor("y", (32,), 8, 128, 0),
                  Tensor("y", (31,), 8, 64, 0), Tensor("y", (32,), 99, 64, 0)):
            with self.assertRaises(ValueError):
                validate_directory([x, y], 128, 32)
        with self.assertRaises(ValueError):
            validate_directory([x], 128, 16)

    def test_hash(self):
        f = io.BytesIO(b"corrupt")
        f.name = "synthetic"
        with self.assertRaisesRegex(ValueError, "hash"):
            verify_file(f, "0"*64)

    def test_missing_and_modified_lock(self):
        with TemporaryDirectory() as d:
            lock = json.loads((MODEL/"verified.json").read_text())
            path = Path(d)/"verified.json"
            path.write_text(json.dumps(lock))
            with self.assertRaises(FileNotFoundError):
                WeightStore(d)
            lock["files"][0]["sha256"] = "f"*64
            path.write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError, "file lock"):
                WeightStore(d)


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = WeightStore(MODEL, rehash=False)
        cls.addClassCleanup(cls.s.close)

    def test_real_pair(self):
        self.assertEqual(len(self.s.tensors), 912)
        self.assertNotIn("output_norm.weight", self.s.tensors)
        self.assertEqual(self.s.tensors["output.weight"].dtype, "Q6_K")
        self.assertEqual(self.s.tensors["token_embd.weight"].dtype, "BF16")
        self.assertEqual(self.s.tensors[PLE].stride, 136)
        self.assertEqual(sum(1 for r in self.s.describe() if r["role"] == "skip-mtp"), 30)

    def test_lookup(self):
        ids = [160003583, 0, 13579, 0]
        before = self.s.ple_reads
        data = self.s.lookup(PLE, ids)
        self.assertEqual(self.s.ple_reads-before, 3)
        self.assertEqual(data, b"".join(self.s.rows(PLE, i) for i in ids))
        for i in (-1, 160003584):
            with self.assertRaises(IndexError):
                self.s.rows(PLE, i)
        with self.assertRaises(ValueError):
            self.s.rows(PLE, 0, 17)

    def test_expert_boundaries(self):
        name = "blk.1.ffn_gate_exps.weight"
        self.assertEqual(len(self.s.rows(name, 511, expert=255)), 448)
        for i, expert in ((0, None), (0, -1), (0, 256), (512, 0)):
            with self.assertRaises(IndexError):
                self.s.rows(name, i, expert=expert)

    def test_external_offsets(self):
        # Read absolute offsets from the independently saved Q1 range responses.
        root = MODEL.parents[2]/"runs"
        for pattern in ("ISTA-DASLab*IQ3_XXS*gguf.json", "ISTA-DASLab*ngram-Q8_0.gguf.json"):
            ref = json.loads(next(root.glob(pattern)).read_text())
            part = ref["fields"]["split.no"] + 1
            with next(MODEL.glob(f"*-{part:05d}-of-00002.gguf")).open("rb") as f:
                for rec in ref["tensors"]:
                    dims = rec["dims"]
                    if len(dims) != 3 and rec["name"] != PLE:
                        continue
                    count = dims[2] if len(dims) == 3 else 1
                    width = rec["bytes"]//count//dims[1]
                    for i in {0, count//2, count-1}:
                        for j in (0, dims[1]//2, dims[1]-1):
                            f.seek(ref["head"] + rec["offset"] + (i*dims[1]+j)*width)
                            self.assertEqual(f.read(width), self.s.rows(
                                rec["name"], j, expert=i if count > 1 else None))

    def test_split(self):
        for suffix, expected in (("ssm_beta_alpha.weight", {"beta":(0,32), "alpha":(32,32)}),
                                 ("attn_qkv_gate.weight", {"qkv":(0,8192), "z":(8192,4096)}),
                                 ("hc_attn_down_inject.weight", {"lowrank":(0,256), "inject":(256,4)})):
            name = "blk.0."+suffix
            self.assertEqual(layout(self.s.tensors[name]), expected)
            for key, (first, n) in expected.items():
                self.assertEqual(self.s.rows(name, n-1, section=key), self.s.rows(name, first+n-1))
                with self.assertRaises(IndexError):
                    self.s.rows(name, n, section=key)

    def test_ssm(self):
        a = [x for t in self.s.tensors if t.endswith(".ssm_a") and not t.startswith("blk.40.")
             for x in struct.unpack("<32f", self.s.rows(t, 0))]
        self.assertEqual(len(a), 960)
        self.assertLess(max(a), 0)

    def test_plan(self):
        p = MemoryPlan.for_store(self.s)
        self.assertEqual(p.blocks, 4)
        self.assertEqual(p.pools()["kv"], 20*MIB)
        self.assertEqual(p.pools()["index_k"], 5*MIB)
        self.assertEqual(p.items()["expert_cache"], 0)
        with self.assertRaises(ValueError):
            MemoryPlan.for_store(self.s, 1025)
        ample = 8192*MIB
        for args, error in (((ample, 0, ample), "RAM"), ((ample, ample, 0), "commit"),
                            ((p.reserve+1, ample, ample), "weights"),
                            ((sum(p.items().values())-1, ample, ample), "workspace")):
            with self.assertRaisesRegex(MemoryError, error):
                p.require(*args)
        self.assertGreater(p.require(ample, ample, ample), 0)


if __name__ == "__main__":
    unittest.main()
