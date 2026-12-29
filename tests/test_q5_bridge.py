"""Run with Q4_MODEL_DIR set for real Q3/Q5 bridge and model checks."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import gc
import hashlib
import json
import os
from pathlib import Path
import unittest

import torch

from nanovllm.weights.grouped import ExpertLayer, GroupedBackend, S
from nanovllm.weights.manifest import WeightStore

MODEL = os.getenv("Q4_MODEL_DIR")
Q3 = "q3_bridge.dll"
Q5 = "q5_bridge.dll"
MIB = 1024**2


def runtime():
    if MODEL:
        root = Path(MODEL).resolve().parents[2]
    else:
        root = Path(__file__).resolve().parents[2]
        if not (root / "runtime/b13735/win").is_dir():
            import subprocess
            common = subprocess.check_output(
                ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                cwd=Path(__file__).resolve().parents[1], text=True)
            root = Path(common.strip()).parents[1]
    return root / "runtime/b13735/win"


def inputs(n):
    x = torch.randn(n, 2048, generator=torch.Generator().manual_seed(5))
    ids = torch.arange(248, 256, dtype=torch.int32).repeat(n, 1)
    weights = torch.arange(1, 9, dtype=torch.float32).repeat(n, 1) / 36
    return x, ids, weights


@unittest.skipUnless(os.name == "nt", "Windows bridge")
class BinaryTests(unittest.TestCase):
    def test_defaults_and_override(self):
        for options, expected in (({}, Q3), ({"binary": Q5}, Q5), ({"binary": None}, Q3)):
            with self.subTest(options=options), GroupedBackend(runtime(), "cpu", **options) as b:
                self.assertEqual(b.binary, expected)
                self.assertEqual(Path(b.lib._name).resolve(), runtime() / expected)
                self.assertEqual(b.info(), dict(reserved=32*MIB, peak=0, graphs=0))
                sizes = (S*4)(0, 0, 0, 0xCAFE)
                b.lib.q3_info(b.arena, sizes)
                self.assertEqual(list(sizes), [32*MIB, 0, 0, 0xCAFE])
            self.assertIsNone(b.ptr)
            self.assertIsNone(b.arena)
        self.assertEqual(GroupedBackend.binary, Q3)

    def test_invalid_binary(self):
        folder = runtime()
        for name in ("", " ", 123, "bad\0.dll", str(folder / Q3),
                     f"../{folder.name}/{Q3}", rf"..\{folder.name}\{Q3}", "./" + Q3):
            with self.subTest(binary=name):
                with self.assertRaises((ValueError, TypeError)):
                    with GroupedBackend(folder, "cpu", binary=name):
                        self.fail("Accepted invalid binary path")

    def test_missing_dll(self):
        name = "missing_q5_bridge_for_test.dll"
        self.assertFalse((runtime() / name).exists())
        kernel = C.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = C.c_void_p
        kernel.GetProcessHandleCount.argtypes = [C.c_void_p, C.POINTER(C.c_ulong)]

        def handles():
            gc.collect()
            count = C.c_ulong()
            self.assertTrue(kernel.GetProcessHandleCount(kernel.GetCurrentProcess(), C.byref(count)))
            return count.value

        def reject():
            with self.assertRaisesRegex(OSError, name):
                GroupedBackend(runtime(), "cpu", binary=name)

        reject()
        before = handles()
        for _ in range(16):
            reject()
        self.assertEqual(handles(), before)


@unittest.skipUnless(MODEL and os.name == "nt", "Set Q4_MODEL_DIR on Windows")
class NativeTests(unittest.TestCase):
    def test_artifacts(self):
        folder = runtime()
        self.assertTrue((folder / Q5).is_file())
        lock = json.loads((Path(MODEL).resolve().parents[2] / "runs/q3/verification.json").read_bytes())
        digest = hashlib.sha256((folder / Q3).read_bytes()).hexdigest()
        self.assertEqual(digest, lock["accepted"])
        self.assertEqual(digest, lock["control"])

    def check_closed(self, b, store, layers):
        self.assertFalse(b.children)
        self.assertIsNone(b.ptr)
        self.assertIsNone(b.arena)
        self.assertEqual(store.leases, 0)
        for layer in layers:
            self.assertIsNone(layer.ptr)
            self.assertFalse(layer.arrays)

    def check_bits(self, actual, expected):
        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))

    def test_cpu_40_layers(self):
        small, full = inputs(2), inputs(128)
        with WeightStore(MODEL, rehash=False) as store:
            def run(binary):
                with GroupedBackend(runtime(), "cpu", binary=binary) as b:
                    layers = [ExpertLayer(store, b, i) for i in range(40)]
                    self.assertEqual(len(b.children), 40)
                    self.assertEqual(store.leases, 40)
                    self.assertEqual(b.info()["graphs"], 0)
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        outputs = list(pool.map(lambda layer: layer(*small)[0], layers))
                    outputs.append(layers[-1](*full)[0])
                    layers[0].close()
                    self.check_bits(layers[-1](*small)[0], outputs[39])
                    self.assertEqual(b.info()["graphs"], 41)
                    self.assertEqual(store.leases, 39)
                self.check_closed(b, store, layers)
                return outputs

            reference = run(Q3)
            for i, output in enumerate(run(Q5)):
                with self.subTest(output=i):
                    self.check_bits(output, reference[i])

    def test_gpu_gather(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        free = torch.cuda.mem_get_info(0)[0]
        if free < 4608*MIB:
            self.skipTest(f"Free VRAM {free // MIB} MiB < 4608 MiB")
        batches = [inputs(n) for n in (1, 128, 3, 128)]
        with WeightStore(MODEL, rehash=False) as store:
            def run(binary):
                with GroupedBackend(runtime(), "cuda:0", binary=binary) as b:
                    layer = ExpertLayer(store, b, 0)
                    self.assertEqual(store.leases, 1)
                    self.assertGreater(layer.allocated, 0)
                    x, ids, probs = batches[1]
                    bad = ids.clone()
                    bad[-1, -1] = bad[-1, 0]
                    with self.assertRaisesRegex(RuntimeError, "duplicate expert"):
                        layer(x, bad, probs)
                    results = [layer(*batch) for batch in batches]
                    self.assertEqual([stats["calls"] for _, stats in results], [1, 8, 1, 8])
                    self.assertEqual(b.info()["graphs"], 3)
                self.check_closed(b, store, [layer])
                torch.cuda.synchronize(0)
                return [out for out, _ in results]

            reference = run(Q3)
            before = torch.cuda.mem_get_info(0)[0]
            for actual, expected in zip(run(Q5), reference):
                self.check_bits(actual, expected)
            after = torch.cuda.mem_get_info(0)[0]
            self.assertLess(before - after, 128*MIB, "GPU arena still reserved")


if __name__ == "__main__":
    unittest.main()
