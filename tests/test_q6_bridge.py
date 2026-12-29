"""Q6 native ABI and fused Qwen4 regression tests on Windows."""
import ctypes as C
import gc
import mmap
import os
from concurrent.futures import CancelledError
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Event, RLock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.layers.hyper_connection import hc_combine, hc_head_mix, hc_mix
from nanovllm.layers.qwen4_gdn import Qwen4GDN
from nanovllm.layers.qwen4_moe import route
from nanovllm.weights import grouped, q6_bridge
from nanovllm.weights.grouped import ExpertLayer, GroupedBackend, P, PackedBank, S, Stats
from nanovllm.weights.manifest import WeightStore
from nanovllm.weights.q6_bridge import (Q6Backend, Q6ExpertLayer, Q6PackedBank,
                                        Q6Resident, Q6Spec)
from scripts.qwen4_q2 import memory

MODEL = os.getenv("Q4_MODEL_DIR")
DLL = Path(MODEL).resolve().parents[2] / "runtime/b13735/win" if MODEL else None
MIB = 1024**2
CUDA = "cuda:0"
BATCHES = (1, 4, 64, 128, 256)


def vram():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(), torch.cuda.mem_get_info()[0]


def hidden(n):
    gen = torch.Generator().manual_seed(600 + n)
    return torch.randn(n, 4, 2048, generator=gen).to(CUDA)


class MappingTests(unittest.TestCase):
    def mapping(self):
        store = WeightStore.__new__(WeightStore)
        store.stack, store.leases = ExitStack(), 0
        store.maps = [store.stack.enter_context(mmap.mmap(-1, 256))]
        names = sorted(q6_bridge._BANK_NAMES) + [
            f"blk.0.ffn_{part}_exps.weight" for part in ("gate", "up", "down")]
        store.tensors = {name: SimpleNamespace(name=name, part=0, offset=0, size=256,
                                               dims=(16, 16), type=2, dtype="Q4_0", expert_stride=1)
                         for name in names}
        return store

    def test_constructor_failure_and_reload(self):
        for cls, api in ((ExpertLayer, "q3_experts"), (Q6ExpertLayer, "q3_experts"),
                         (PackedBank, "q3_bank"), (Q6PackedBank, "q6_bank")):
            with self.subTest(cls=cls), patch.object(grouped, "LOCK", [(256, 0)]), \
                    patch.object(torch.cuda, "current_device", return_value=0):
                self.check_reload(cls, api)

    def check_reload(self, cls, api):
        expert = api == "q3_experts"
        args = (0,) if expert else ()
        freed = []

        def allocate(arena, specs, count, out, sizes):
            C.cast(out, C.POINTER(P))[0] = 123
            return status

        backend = Q6Backend.__new__(Q6Backend)
        backend.gpu, backend.ptr, backend.arena = True, P(1), P(2)
        backend.lock, backend.children = RLock(), set()
        backend.lib = SimpleNamespace(q2_error=lambda: b"allocation failure")
        setattr(backend.lib, api, allocate)
        setattr(backend.lib, api + "_free", lambda ptr: freed.append(ptr.value))
        status = -1
        store = self.mapping()
        with self.assertRaisesRegex(RuntimeError, "^allocation failure$"):
            with store:
                cls(store, backend, *args)
        self.assertEqual(freed, [123])
        self.assertEqual((store.leases, len(backend.children)), (0, 0))
        self.assertTrue(store.maps[0].closed)

        status = 0
        with self.mapping() as store:
            with cls(store, backend, *args) as handle:
                self.assertEqual(backend.children, {handle})
                self.assertEqual(store.leases, int(expert))
                if expert:
                    with self.assertRaisesRegex(RuntimeError, "Active expert views"):
                        store.close()
                    with self.assertRaises(BufferError):
                        store.maps[0].close()
                    store.maps[0][0] = 42
                    self.assertEqual([a[0] for a in handle.arrays], [42] * 3)
            self.assertEqual((store.leases, len(backend.children)), (0, 0))
        self.assertTrue(store.maps[0].closed)
        self.assertEqual(freed, [123, 123])


class BackendTests(unittest.TestCase):
    def test_options(self):
        for key, values in (("threads", (True, 0, 65, 1.5)),
                            ("scratch_bytes", (False, -1, 1.5, 2**(8*C.sizeof(S)))),
                            ("binary", (None, "", " x", "..", "x/y", "x\\y", "x:y", "x\0"))):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    Q6Backend(DLL, "cpu", **{key: value})
        with self.assertRaises(ValueError):
            Q6Backend(DLL, "cuda:1")

    @unittest.skipUnless(MODEL and os.name == "nt", "Set Q4_MODEL_DIR on Windows")
    def test_arena_and_legacy_abi(self):
        with Q6Backend(DLL, "cpu", scratch_bytes=16*MIB) as b:
            self.assertEqual(b.info(), dict(reserved=16*MIB, peak=0, graphs=0))
            self.assertEqual(Path(b.lib._name).resolve(), DLL / "q6_bridge.dll")
            out = P()
            for args in ((None, 1, 0, C.byref(out)), (b.ptr, 0, 0, C.byref(out)),
                         (b.ptr, 65, 0, C.byref(out)), (b.ptr, 1, 0, None)):
                self.assertEqual(b.lib.q6_arena(*args), -1)
                self.assertFalse(out)
            b.check(b.lib.q3_arena(b.ptr, 1, C.byref(out)))
            try:
                sizes = (S*4)(0, 0, 0, 0xCAFE)
                b.lib.q3_info(out, sizes)
                self.assertEqual(list(sizes), [32*MIB, 0, 0, 0xCAFE])
            finally:
                b.lib.q3_drop(out)
            with self.assertRaises(ValueError):
                Q6PackedBank(None, b)
        b.close()
        self.assertIsNone(b.arena)
        self.assertIsNone(b.ptr)
        self.assertFalse(b.children)
        with GroupedBackend(DLL, "cpu", binary="q6_bridge.dll") as legacy:
            self.assertEqual(legacy.info()["reserved"], 32*MIB)
        self.assertEqual(GroupedBackend.binary, "q3_bridge.dll")


@unittest.skipUnless(MODEL and os.name == "nt" and torch.cuda.is_available(),
                     "Requires Q4_MODEL_DIR and Windows CUDA")
class LifecycleTests(unittest.TestCase):
    def test_resident_rollback(self):
        with WeightStore(MODEL, rehash=False) as store, Q6Backend(DLL, CUDA) as gpu:
            mem = memory()
            with self.assertRaises(ValueError):
                Q6Resident(store, gpu, mem, length=0)
            with self.assertRaises(MemoryError):
                Q6Resident(store, gpu, dict(mem, free=0))
            # Corrupt only a detached metadata copy. The dense loader fails
            # after native bank construction, exercising the real ExitStack.
            bad = copy(store)
            bad.tensors = store.tensors.copy()
            name = "blk.3.attn_k.weight"
            bad.tensors[name] = replace(bad.tensors[name], offset=len(bad.maps[bad.tensors[name].part]))
            before = vram()
            with self.assertRaises(ValueError):
                Q6Resident(bad, gpu, mem)
            self.assertFalse(gpu.children)
            self.assertEqual(store.leases, 0)
            self.assertEqual(vram()[0], before[0])
        self.assertEqual(vram()[0], 0)

    def test_synthetic_linear_and_bank_failures(self):
        weight = torch.tensor([[2., -1., 4.], [0., 3., 1.]])
        spec = Q6Spec(0, 2, (3, 2, 0, 0), weight.nbytes, weight.data_ptr())
        x = torch.tensor([[1., 2., 3.], [-2., 1., 0.]], device=CUDA)
        out = torch.empty(2, 2, device=CUDA)
        with Q6Backend(DLL, CUDA, scratch_bytes=MIB) as gpu:
            bank, size = P(), S()
            create = gpu.lib.q6_bank
            for args in ((None, C.byref(spec), 1, C.byref(bank), C.byref(size)),
                         (gpu.arena, None, 1, C.byref(bank), C.byref(size)),
                         (gpu.arena, C.byref(spec), 0, C.byref(bank), C.byref(size)),
                         (gpu.arena, C.byref(spec), 1025, C.byref(bank), C.byref(size)),
                         (gpu.arena, C.byref(spec), 1, None, C.byref(size)),
                         (gpu.arena, C.byref(spec), 1, C.byref(bank), None)):
                self.assertEqual(create(*args), -1)
                self.assertFalse(bank)
            for field, value in (("src", None), ("ndims", 3), ("type", 99),
                                 ("bytes", weight.nbytes - 1), ("ne", (0, 2, 0, 0)),
                                 ("ne", (3, 248321, 0, 0))):
                bad = Q6Spec.from_buffer_copy(spec)
                setattr(bad, field, value)
                specs = (Q6Spec * 2)(spec, bad)
                size.value = 1
                self.assertEqual(create(gpu.arena, specs, 2, C.byref(bank), C.byref(size)), -1)
                self.assertFalse(bank)
                self.assertEqual(size.value, 0)
            gpu.check(create(gpu.arena, C.byref(spec), 1, C.byref(bank), C.byref(size)))
            try:
                self.assertGreaterEqual(size.value, weight.nbytes)
                linear = gpu.lib.q6_linear
                for gate, up, down, k, n in ((1, -1, -1, 3, 2), (0, 0, -1, 3, 2),
                                             (0, -1, -1, 2, 2), (0, -1, -1, 3, 3)):
                    self.assertEqual(linear(bank, gate, up, down, 2, k, n,
                                            x.data_ptr(), out.data_ptr(), None), -1)
                gpu.check(linear(bank, 0, -1, -1, 2, 3, 2, x.data_ptr(), out.data_ptr(), None))
                self.assertTrue(torch.equal(out.cpu(), x.cpu() @ weight.T))
                self.assertEqual(gpu.info()["graphs"], 1)
            finally:
                gpu.lib.q6_bank_free(bank)
        self.assertFalse(gpu.children)
        self.assertIsNone(gpu.arena)


@unittest.skipUnless(MODEL and os.name == "nt" and torch.cuda.is_available(),
                     "Requires Q4_MODEL_DIR and Windows CUDA")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.initial = vram()
        if cls.initial[0]:
            raise AssertionError("Expected a clean CUDA allocator")
        cls.store = stack.enter_context(WeightStore(MODEL, rehash=False))
        cls.gpu = stack.enter_context(Q6Backend(DLL, CUDA))
        cls.cpu = stack.enter_context(Q6Backend(DLL, "cpu"))
        cls.resident = stack.enter_context(Q6Resident(cls.store, cls.gpu, memory()))
        cls.bank = cls.resident.bank
        cls.gdn = stack.enter_context(Q6ExpertLayer(cls.store, cls.cpu, 0))
        cls.qsa = stack.enter_context(Q6ExpertLayer(cls.store, cls.cpu, 3))

    @classmethod
    def tearDownClass(cls):
        cls.gpu.close()
        cls.cpu.close()
        cls.resident.close()
        cls.bank.close()
        cls.gdn.close()
        cls.qsa.close()
        if cls.store.leases or cls.gpu.children or cls.cpu.children:
            raise AssertionError((cls.store.leases, cls.gpu.children, cls.cpu.children))
        if any(handle.ptr for handle in (cls.gdn, cls.qsa, cls.gpu, cls.cpu, cls.bank, cls.resident)):
            raise AssertionError("Live native handle after close")
        live, free = vram()
        if live != 0:
            raise AssertionError(f"Live CUDA tensors after close: {live}")
        print("CUDA free bytes before/after:", cls.initial[1], free, flush=True)
        if cls.initial[1] - free >= 128*MIB:
            raise AssertionError("Native VRAM did not return within the Q5 release bound")

    def test_batch_scratch(self):
        model = Qwen4GDN.from_resident(self.resident, 0)
        peak = self.gpu.info()["peak"]
        for n in BATCHES:
            with self.subTest(tokens=n):
                x = hidden(n)
                state = model.new_state()
                out, stats = self.bank.gdn_moe_layer(0, self.gdn, x, state.conv_state,
                                                     state.recurrent_state)
                self.assertEqual(stats["calls"], (n+127)//128)
                self.assertEqual(out.shape, x.shape)
                for t in (out, state.conv_state, state.recurrent_state):
                    self.assertTrue(torch.isfinite(t).all())
                    self.assertGreater(t.count_nonzero().item(), 0)
                y, inj = self.bank.hc_mix(3, x)
                post, stats = self.bank.qsa_post_moe_layer(3, self.qsa, x, y, inj)
                self.assertEqual(stats["calls"], (n+127)//128)
                self.assertEqual(post.shape, x.shape)
                self.assertTrue(torch.isfinite(post).all())
                self.assertFalse(torch.equal(post, x))
                info = self.gpu.info()
                self.assertEqual(info["reserved"], 128*MIB)
                self.assertGreaterEqual(info["peak"], peak)
                self.assertGreater(info["peak"], 0)
                peak = info["peak"]
                self.assertLessEqual(info["peak"], info["reserved"])

    def connection(self, x, layer, kind):
        prefix = f"blk.{layer}.hc_{kind}_"
        norm = self.resident.dense[prefix + "norm.weight"]
        return hc_mix(x, norm, partial(self.bank.linear, prefix + "down_inject.weight"),
                      partial(self.bank.linear, prefix + "up.weight"))

    def checked_mix(self, x, layer, kind):
        # Validate HC independently, then use its exact output as the
        # quantized projections' input. A single ULP can change a Q8 bin.
        mixed, inject = self.bank.hc_mix(layer, x, kind)
        ref, ref_inject = self.connection(x, layer, kind)
        torch.testing.assert_close(mixed, ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(inject, ref_inject, rtol=1e-5, atol=1e-6)
        return mixed, inject

    def reference_moe(self, x, experts):
        layer = experts.namespace[1]
        # Use the same GGML matrix projection as the fused router, then
        # independently select and normalize the top eight on the host.
        logits = self.bank.linear(f"blk.{layer}.ffn_gate_inp.weight", x).cpu()
        scores, ids = logits.softmax(-1).topk(8, dim=1)
        routed, _ = experts(x.cpu(), ids.int(), scores / scores.sum(1, keepdim=True))
        prefix = f"blk.{layer}.ffn_"
        gate = self.resident.dense[prefix+"gate_inp_shexp.weight"].cpu()
        scale = (x.cpu() @ gate).sigmoid().to(CUDA)
        common = self.bank.linear(prefix+"gate_shexp.weight", x, prefix+"up_shexp.weight",
                                  prefix+"down_shexp.weight")
        return routed.to(CUDA) + common * scale[:, None]

    def test_reference_gdn(self):
        gdn = Qwen4GDN.from_resident(self.resident, 0)
        # The fused bank expands BF16 to F32 and uses GGML for this projection.
        gdn.beta_alpha = (partial(self.bank.linear, "blk.0.ssm_beta_alpha.weight"), None, None)
        fused, reference = gdn.new_state(), gdn.new_state()
        for n in (1, 4, 1):
            x = hidden(n)
            before = x.clone()
            mixed, inj = self.checked_mix(x, 0, "attn")
            y = gdn.forward(mixed, reference, mode="recurrent")
            h = hc_combine(x, y, inj)
            ff, inject = self.checked_mix(h, 0, "ffn")
            routed = self.reference_moe(ff, self.gdn)
            expected = hc_combine(h, routed, inject)
            actual, stats = self.bank.gdn_moe_layer(0, self.gdn, x, fused.conv_state,
                                                   fused.recurrent_state)
            self.assertEqual(stats["calls"], 1)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(fused.conv_state, reference.conv_state, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(fused.recurrent_state, reference.recurrent_state,
                                       rtol=1e-4, atol=1e-5)
            self.assertTrue(torch.equal(x, before))

    def test_reference_qsa(self):
        for n in (1, 4):
            x = hidden(n)
            mixed, inj = self.connection(x, 3, "attn")
            actual, inject = self.bank.hc_mix(3, x)
            torch.testing.assert_close(actual, mixed, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(inject, inj, rtol=1e-5, atol=1e-6)
            h = hc_combine(x, mixed, inj)
            ff, inject = self.checked_mix(h, 3, "ffn")
            routed = self.reference_moe(ff, self.qsa)
            expected = hc_combine(h, routed, inject)
            actual, stats = self.bank.qsa_post_moe_layer(3, self.qsa, x, mixed, inj.contiguous())
            self.assertEqual(stats["calls"], 1)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_head(self):
        x = hidden(65)
        dense = self.resident.dense
        logits = self.bank.head_logits(x)
        self.assertEqual(logits.shape, (65, 248320))
        self.assertTrue(torch.isfinite(logits).all())
        for start in (0, 64):
            expected = self.bank.head_logits(x[start:start+64])
            self.assertTrue(torch.equal(logits[start:start+64], expected))
        for n in (1, 4):
            mixed = hc_head_mix(x[:n], dense["output_hc_norm.weight"],
                                partial(self.bank.linear, "output_hc_down.weight"),
                                partial(self.bank.linear, "output_hc_up.weight"))
            expected = self.bank.linear("output.weight", mixed)
            torch.testing.assert_close(self.bank.head_logits(x[:n]), expected, rtol=1e-4, atol=1e-5)

    def test_gpu_preload(self):
        x = hidden(4)
        y, inj = self.bank.hc_mix(3, x)
        ff, _ = self.bank.hc_mix(3, hc_combine(x, y, inj), "ffn")
        _, ids, _ = route(ff.cpu(), self.resident.dense["blk.3.ffn_gate_inp.weight"].cpu())
        unique = ids.unique().numel()
        with Q6Backend(DLL, CUDA, scratch_bytes=16*MIB) as gpu:
            with Q6ExpertLayer(self.store, gpu, 3, budget=0) as small:
                with self.assertRaisesRegex(RuntimeError, "full GPU"):
                    self.bank.preload_experts(small)
            with Q6ExpertLayer(self.store, gpu, 3) as full:
                self.assertEqual(full.slots, 256)
                self.assertEqual(gpu.info()["reserved"], 16*MIB)
                expected, stats = self.bank.qsa_post_moe_layer(3, full, x, y, inj)
                self.assertEqual((stats["misses"], stats["bytes"]), (unique, unique*full.stride))
                full.reset()
                cold = self.bank.preload_experts(full)
                self.assertEqual((cold["misses"], cold["hits"], cold["bytes"]),
                                 (256, 0, 256*full.stride))
                warm = self.bank.preload_experts(full)
                self.assertEqual((warm["misses"], warm["hits"], warm["bytes"]), (0, 256, 0))
                actual, stats = self.bank.qsa_post_moe_layer(3, full, x, y, inj)
                self.assertEqual((stats["misses"], stats["hits"], stats["bytes"]), (0, unique, 0))
                self.assertGreater(gpu.info()["peak"], 0)
                self.assertLessEqual(gpu.info()["peak"], 16*MIB)
                self.assertTrue(torch.equal(actual, expected))
                long = hidden(256)
                block, inject = self.bank.hc_mix(3, long)
                result, stats = self.bank.qsa_post_moe_layer(3, full, long, block, inject)
                self.assertEqual(result.shape, long.shape)
                self.assertTrue(torch.isfinite(result).all())
                self.assertGreaterEqual(stats["calls"], 16)
                self.assertEqual((stats["misses"], stats["bytes"], stats["evictions"]), (0, 0, 0))
                self.assertLessEqual(gpu.info()["peak"], 16*MIB)
            self.assertFalse(gpu.children)
        self.assertIsNone(gpu.arena)
        self.assertEqual(self.store.leases, 2)

    def test_native_boundary_errors(self):
        b, bank = self.gpu, self.bank
        x = hidden(1)
        y, inj = bank.hc_mix(3, x)
        out = torch.full_like(x, -1)
        state = Qwen4GDN.from_resident(self.resident, 0).new_state()
        stream = torch.cuda.current_stream().cuda_stream
        stats = C.byref(Stats())
        head = bank.head_ids
        logits = torch.full((1, 248320), -1., device=CUDA)
        cases = (
            (b.lib.q6_linear, [bank.ptr, bank.idx["blk.0.ffn_gate_inp.weight"], -1, -1,
                               1, 2048, 256, y.data_ptr(), out.data_ptr(), stream], 4, (7, 8)),
            (b.lib.q6_hc_mix, [bank.ptr, *bank.hc_ids[0, "attn"], 1, x.data_ptr(),
                              y.data_ptr(), inj.data_ptr(), stream], 4, (5, 6, 7)),
            (b.lib.q6_head_logits, [bank.ptr, *head, 1, x.data_ptr(), logits.data_ptr(), stream],
             5, (6, 7)),
            (b.lib.q6_gdn_moe_layer, [bank.ptr, self.gdn.ptr, 0, 1, C.byref(bank.gdn_ids[0]),
                                      x.data_ptr(), out.data_ptr(), state.conv_state.data_ptr(),
                                      state.recurrent_state.data_ptr(), stream, stats], 3,
             (1, 4, 5, 6, 7, 8)),
            (b.lib.q6_qsa_post_moe_layer, [bank.ptr, self.qsa.ptr, 3, 1, C.byref(bank.qsa_post_ids[3]),
                                           x.data_ptr(), y.data_ptr(), inj.data_ptr(), out.data_ptr(),
                                           stream, stats], 3, (1, 4, 5, 6, 7, 8)),
        )
        for fn, args, batch, pointers in cases:
            def reject(index, value):
                params = args.copy()
                params[index] = value
                with self.subTest(entry=fn.__name__, index=index, value=value):
                    self.assertEqual(fn(*params), -1)
                    self.assertTrue(b.lib.q2_error())

            for index in (0, *pointers):
                reject(index, None)
            for n in (-1, 0, 257):
                reject(batch, n)
            if batch == 3:
                for layer in (-1, 40, 3 if args[2] == 0 else 0):
                    reject(2, layer)
                ids = type(args[4]._obj).from_buffer_copy(args[4]._obj)
                ids.ffn_down_shexp = len(bank.idx)
                reject(4, C.byref(ids))
            else:
                reject(1, -1)
                reject(1, len(bank.idx))
        self.assertEqual(b.lib.q6_experts_preload(None, stats), -1)
        self.assertTrue((out == -1).all())
        self.assertTrue((logits == -1).all())
        self.assertFalse(state.conv_state.any())
        self.assertFalse(state.recurrent_state.any())

    def test_invalid_inputs(self):
        b = self.bank
        x = hidden(4)
        y, inj = b.hc_mix(3, x)
        state = Qwen4GDN.from_resident(self.resident, 0).new_state()
        conv, rec = state.conv_state, state.recurrent_state
        for bad in (None, x[:0], x[:1].expand(257, -1, -1).contiguous(), x.cpu(),
                    x.half(), x.bfloat16(), x.transpose(0, 1), x.clone().requires_grad_(),
                    torch._neg_view(x), x[:, :3], x.reshape(4, -1)):
            with self.subTest(tensor=type(bad), shape=getattr(bad, "shape", None)):
                with self.assertRaises(ValueError):
                    b.head_logits(bad)
                with self.assertRaises(ValueError):
                    b.gdn_moe_layer(0, self.gdn, bad, conv, rec)
        for layer in (True, -1, 40, 0.0):
            with self.assertRaises(ValueError):
                b.hc_mix(layer, x)
            with self.assertRaises(ValueError):
                Q6ExpertLayer(self.store, self.cpu, layer)
        with self.assertRaises(ValueError):
            b.hc_mix(0, x, "bad")
        with self.assertRaises(ValueError):
            b.gdn_moe_layer(0, self.qsa, x, conv, rec)
        with self.assertRaises(ValueError):
            b.gdn_moe_layer(3, self.qsa, x, conv, rec)
        with self.assertRaises(ValueError):
            b.qsa_post_moe_layer(0, self.gdn, x, y, inj)
        with self.assertRaises(TypeError):
            b.preload_experts(None)
        for budget in (-1, True, 1):
            with self.assertRaises(ValueError):
                Q6ExpertLayer(self.store, self.cpu, 0, budget)
        for bad in (conv.T, conv.half(), conv.cpu(), None):
            with self.assertRaises(ValueError):
                b.gdn_moe_layer(0, self.gdn, x, bad, rec)
        with self.assertRaises(ValueError):
            b.gdn_moe_layer(0, self.gdn, x, rec.flatten()[:conv.numel()].view_as(conv), rec)
        with self.assertRaises(ValueError):
            b.gdn_moe_layer(0, self.gdn, x, x[:3].view_as(conv), rec)
        for bad in (inj.T, inj.half(), inj.cpu(), inj[:1], None):
            with self.assertRaises(ValueError):
                b.qsa_post_moe_layer(3, self.qsa, x, y, bad)
        name = "blk.0.ffn_gate_inp.weight"
        for bad in (y.cpu(), y.double(), y.T, y[:0], y.requires_grad_()):
            with self.assertRaises(ValueError):
                b.linear(name, bad)
        y.requires_grad_(False)
        for bad in (y[:, :256], torch.empty(4, 256), torch.empty(256, 4, device=CUDA).T):
            with self.assertRaises(ValueError):
                b.linear(name, y, out=bad)
        with self.assertRaises(ValueError):
            b.linear(name, y, up=name)
        with self.assertRaises(KeyError):
            b.linear("missing.weight", y)
        self.assertEqual(self.store.leases, 2)

    def test_expert_routes_and_lifetime(self):
        x = torch.ones(1, 2048)
        ids = torch.arange(248, 256, dtype=torch.int32).view(1, 8)
        weights = torch.full((1, 8), 0.125)
        with Q6ExpertLayer(self.store, self.cpu, 0) as layer:
            self.assertEqual(self.store.leases, 3)
            with self.assertRaisesRegex(RuntimeError, "Active expert views"):
                self.store.close()
            for value in (-1, 256, 248):
                bad = ids.clone()
                bad[0, -1] = value
                with self.assertRaisesRegex(RuntimeError, "duplicate expert|invalid route"):
                    layer(x, bad, weights)
            for value in (-1, float("nan"), float("inf")):
                with self.assertRaisesRegex(RuntimeError, "invalid route"):
                    layer(x, ids, torch.full_like(weights, value))
            with self.assertRaises(ValueError):
                layer(x, ids.long(), weights)
            out, stats = layer(x, ids, weights)
            self.assertEqual(stats["calls"], 1)
            self.assertTrue(torch.isfinite(out).all())
            with GroupedBackend(DLL, "cpu") as q3:
                with ExpertLayer(self.store, q3, 0) as reference:
                    expected, _ = reference(x, ids, weights)
                    self.assertTrue(torch.equal(out, expected))
        layer.close()
        self.assertEqual(self.store.leases, 2)
        self.assertFalse(layer.arrays)
        with self.assertRaisesRegex(RuntimeError, "Closed"):
            layer(x, ids, weights)
        with self.assertRaisesRegex(RuntimeError, "Closed"):
            self.bank.preload_experts(layer)

    def test_cancellation_and_failed_route(self):
        b = self.bank
        x = hidden(4)
        y, inj = b.hc_mix(3, x)
        state = Qwen4GDN.from_resident(self.resident, 0).new_state()
        conv, rec = state.conv_state, state.recurrent_state
        conv.normal_()
        rec.normal_()
        original = state.clone()
        event = Event()
        event.set()
        for call in (partial(b.hc_mix, 3, x), partial(b.head_logits, x),
                     partial(b.linear, "blk.0.ffn_gate_inp.weight", y),
                     partial(b.gdn_moe_layer, 0, self.gdn, x, conv, rec),
                     partial(b.qsa_post_moe_layer, 3, self.qsa, x, y, inj),
                     partial(b.preload_experts, self.gdn)):
            with self.assertRaises(CancelledError):
                call(cancel=event)
            with self.assertRaises(TypeError):
                call(cancel=True)

        class CancelAfterCompute:
            calls = 0

            def is_set(self):
                self.calls += 1
                return self.calls == 2

        cancel = CancelAfterCompute()
        with self.assertRaises(CancelledError):
            b.gdn_moe_layer(0, self.gdn, x, conv, rec, cancel=cancel)
        self.assertEqual(cancel.calls, 2)
        with self.assertRaisesRegex(RuntimeError, "nonfinite router"):
            b.gdn_moe_layer(0, self.gdn, torch.full_like(x, float("nan")), conv, rec)
        self.assertTrue(torch.equal(conv, original.conv_state))
        self.assertTrue(torch.equal(rec, original.recurrent_state))
        expected, _ = b.gdn_moe_layer(0, self.gdn, x, original.conv_state, original.recurrent_state)
        actual, _ = b.gdn_moe_layer(0, self.gdn, x, conv, rec, cancel=Event())
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(conv, original.conv_state))
        self.assertTrue(torch.equal(rec, original.recurrent_state))

    def test_stream_handoff_and_reuse(self):
        bank = self.bank
        a, b = torch.cuda.Stream(), torch.cuda.Stream()
        x = hidden(64)
        expected = bank.head_logits(x)
        torch.cuda.synchronize()
        with torch.cuda.stream(a):
            for stream in (b, 0, a.cuda_stream):
                with self.assertRaises(ValueError):
                    bank.head_logits(x, stream=stream)
            first = bank.head_logits(x.clone(), stream=a)
        # Immediately reuse the same workspace on another stream.
        with torch.cuda.stream(b):
            second = bank.head_logits(-x, stream=b)
        with torch.cuda.stream(a):
            third = bank.head_logits(x, stream=a)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(first, expected))
        self.assertTrue(torch.equal(third, expected))
        self.assertTrue(torch.equal(second, bank.head_logits(-x)))

        x = hidden(4)
        y, inj = bank.hc_mix(3, x)
        reference, _ = bank.qsa_post_moe_layer(3, self.qsa, x, y, inj)
        state = Qwen4GDN.from_resident(self.resident, 0).new_state()
        ref = state.clone()
        gdn, _ = bank.gdn_moe_layer(0, self.gdn, x, ref.conv_state, ref.recurrent_state)
        torch.cuda.synchronize()
        with torch.cuda.stream(a):
            out, _ = bank.gdn_moe_layer(0, self.gdn, x.clone(), state.conv_state,
                                        state.recurrent_state, stream=a)
        with torch.cuda.stream(b):
            post, _ = bank.qsa_post_moe_layer(3, self.qsa, x, y, inj, stream=b)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, gdn))
        self.assertTrue(torch.equal(post, reference))
        self.assertTrue(torch.equal(state.conv_state, ref.conv_state))
        self.assertTrue(torch.equal(state.recurrent_state, ref.recurrent_state))

    def test_same_arena_rejected(self):
        x = hidden(1)
        y, inj = self.bank.hc_mix(3, x)
        out = torch.full_like(x, -1)
        with Q6ExpertLayer(self.store, self.gpu, 3, budget=0) as experts:
            with self.assertRaisesRegex(ValueError, "separate"):
                self.bank.qsa_post_moe_layer(3, experts, x, y, inj)
            status = self.gpu.lib.q6_qsa_post_moe_layer(
                self.bank.ptr, experts.ptr, 3, 1, C.byref(self.bank.qsa_post_ids[3]),
                x.data_ptr(), y.data_ptr(), inj.data_ptr(), out.data_ptr(),
                torch.cuda.current_stream().cuda_stream, C.byref(Stats()))
            with self.assertRaisesRegex(RuntimeError, "separate arena"):
                self.gpu.check(status)
            self.assertTrue((out == -1).all())

    def test_scratch_overflow_and_recovery(self):
        x = hidden(256)
        state = Qwen4GDN.from_resident(self.resident, 0).new_state()
        conv, rec = state.conv_state, state.recurrent_state
        with Q6Backend(DLL, CUDA, scratch_bytes=16*MIB) as gpu:
            with Q6PackedBank(self.store, gpu) as bank:
                with self.assertRaisesRegex(RuntimeError, "scratch capacity exceeded"):
                    bank.gdn_moe_layer(0, self.gdn, x, conv, rec)
                self.assertFalse(conv.any())
                self.assertFalse(rec.any())
                actual, stats = bank.gdn_moe_layer(0, self.gdn, x[:1], conv, rec)
                self.assertEqual(stats["calls"], 1)
                self.assertTrue(torch.isfinite(actual).all())
                self.assertLessEqual(gpu.info()["peak"], 16*MIB)
            bank.close()
            self.assertFalse(gpu.children)
            with self.assertRaisesRegex(RuntimeError, "Closed"):
                bank.head_logits(x[:1])

    def test_no_growth_after_warmup(self):
        x = hidden(4)
        y, inj = self.bank.hc_mix(3, x)

        def run():
            out, _ = self.bank.qsa_post_moe_layer(3, self.qsa, x, y, inj)
            return out.cpu()

        expected = run()
        info = self.gpu.info()
        live, free = vram()
        for _ in range(12):
            self.assertTrue(torch.equal(run(), expected))
        self.assertEqual(self.gpu.info(), info)
        after, available = vram()
        self.assertEqual(after, live)
        self.assertLess(free - available, 16*MIB)


if __name__ == "__main__":
    unittest.main()
