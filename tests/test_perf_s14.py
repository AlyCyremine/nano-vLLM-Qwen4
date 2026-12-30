"""S1.4 contracts. Native runs use two layers and at most three tokens per call."""
import ctypes as C
from concurrent.futures import CancelledError
from contextlib import ExitStack, nullcontext
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from threading import Event, RLock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from nanovllm.layers.ple import PLEConfig, Qwen4PLE
from nanovllm.layers.qsa import QSAConfig, Qwen4QSA, _packed_linear
from nanovllm.models import qwen4_q6 as engine
from nanovllm.weights import q6_bridge as bridge
from nanovllm.weights.gguf import Tensor
from nanovllm.weights.manifest import WeightStore
from tests.test_perf_s0 import SHA, STABLE, TimedModel
from tests.test_q6_engine import TinyBank
import qwen4_perf_s14 as perf
import qwen4_q6 as q6


NON_BOOLS = (1, 0, "1", None)
WINDOWS_CUDA = os.name == "nt" and torch.cuda.is_available()


def exact(actual, expected):
    # Also distinguish signed zero and changes to non-live storage.
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise AssertionError((actual.dtype, actual.shape, expected.dtype, expected.shape))
    torch.testing.assert_close(actual.contiguous().view(torch.uint8),
                               expected.contiguous().view(torch.uint8), rtol=0, atol=0)


class BridgeValidation(unittest.TestCase):
    """Reject invalid arguments before stream lookup, even on a CPU-only host."""
    def setUp(self):
        def backend():
            b = object.__new__(bridge.Q6Backend)
            b.device, b.gpu, b.lock, b.ptr = torch.device("cpu"), False, RLock(), bridge.P(1)
            return b

        bank = self.bank = object.__new__(bridge.Q6PackedBank)
        bank.backend, bank.ptr, bank.store = backend(), bridge.P(1), object()
        bank.gdn_ids, bank.qsa_post_ids, bank.hc_ids = {0: None}, {3: None}, {(3, "attn"): ()}
        bank.ts = {"output.weight": SimpleNamespace(dims=(2048, 32))}

        def expert(i):
            ex = object.__new__(bridge.Q6ExpertLayer)
            ex.store, ex.backend, ex.namespace, ex.ptr = bank.store, backend(), ("rev", i), bridge.P(1)
            return ex

        h = self.hidden = torch.empty(1, 4, 2048)
        self.conv, self.rec = torch.empty(8192, 3), torch.empty(32, 128, 128)
        self.gdn = partial(bank.gdn_moe_layer, 0, expert(0), h, self.conv, self.rec)
        self.post = partial(bank.qsa_post_moe_layer, 3, expert(3), h)
        self.y, self.inj = torch.empty(1, 2048), torch.empty(1, 4)
        self.mix = partial(bank.hc_mix, 3, h)
        self.head = partial(bank.head_logits, h)

    def test_strict_return_stats(self):
        for fn in (self.gdn, partial(self.post, self.y, self.inj)):
            for bad in NON_BOOLS:
                with self.subTest(fn=fn.func.__name__, bad=bad):
                    with self.assertRaisesRegex(TypeError, "return_stats"):
                        fn(return_stats=bad)

    def test_all_output_contracts(self):
        for op, fn, key, shape in (
                ("gdn", self.gdn, "out", self.hidden.shape),
                ("post", partial(self.post, self.y, self.inj), "out", self.hidden.shape),
                ("mixed", self.mix, "mixed", self.y.shape),
                ("inject", self.mix, "inject", self.inj.shape),
                ("head", self.head, "out", (1, 32))):
            x = torch.empty(shape)
            bad = dict(shape=x[..., :-1], dtype=x.half(), device=x.to("meta"),
                       strides=torch.empty(*shape, 2)[..., 0], grad=x.clone().requires_grad_(),
                       neg=x._neg_view(), conj=x.to(torch.complex64).conj(), non_tensor=object())
            for case, value in bad.items():
                with self.subTest(op=op, case=case), self.assertRaises(ValueError):
                    fn(**{key: value})

    def test_partial_aliases_with_inputs_state_and_between_outputs(self):
        h = self.hidden
        out = torch.empty_like(h)
        view = out.flatten()
        calls = {
            "gdn_hidden": partial(self.gdn, out=h),
            "conv": partial(self.gdn, out=self.conv.flatten()[1:8193].view_as(h)),
            "rec": partial(self.gdn, out=self.rec.flatten()[-8192:].view_as(h)),
            "post_hidden": partial(self.post, self.y, self.inj, out=h),
            "y": partial(self.post, view[1:2049].view_as(self.y), self.inj, out=out),
            "inj": partial(self.post, self.y, view[-4:].view_as(self.inj), out=out),
            "mixed": partial(self.mix, mixed=h[:, 1]),
            "inject": partial(self.mix, inject=h[:, 2, 3:7]),
            "cross": partial(self.mix, mixed=view[:2048][None], inject=view[2047:2051][None]),
            "head": partial(self.head, out=h[:, 3, -32:]),
        }
        for name, fn in calls.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Overlapping"):
                fn()
        self.assertFalse(bridge._overlap(view[:2048], view[2048:2052]))


class StateChecks(unittest.TestCase):
    def state_equal(self, a, b):
        self.assertEqual(a.seq_len, b.seq_len)
        self.assertFalse(a._busy or hasattr(a, "_decode_buffers"))
        for group in ("gdn", "ple", "qsa"):
            left, right = getattr(a, group), getattr(b, group)
            self.assertEqual(left.keys(), right.keys())
            for i, layer in left.items():
                self.assertEqual(vars(layer).keys(), vars(right[i]).keys())
                for key, value in vars(layer).items():
                    ref = getattr(right[i], key)
                    if torch.is_tensor(value):
                        exact(value, ref)
                    else:
                        self.assertEqual(value, ref)


@unittest.skipUnless(WINDOWS_CUDA, "Requires Windows CUDA")
class NativeTests(StateChecks):
    def test_nullable_stats_output_abi_and_two_layer_scan(self):
        root = q6.q5.deployment()
        runtime = root / "runtime/b13735/win"
        folder = Path(os.getenv("Q4_MODEL_DIR") or root / "models/Qwen4-35B-A3B/GSQ-RCO-IQ3_XXS-Q8_0")
        if not runtime.is_dir() or not (folder / "verified.json").is_file():
            self.skipTest("Requires b13735 and local GGUF shards for layers 0 and 3")
        path, digest = perf.cli.verify_bridge_binary(runtime, STABLE)
        self.assertEqual(digest, SHA)
        with WeightStore(folder, rehash=False) as store:
            with ExitStack() as stack:
                enter = stack.enter_context
                gpu = enter(bridge.Q6Backend(runtime, "cuda:0"))
                cpu = enter(bridge.Q6Backend(runtime, "cpu"))
                self.assertEqual(Path(gpu.lib._name).resolve(), path)
                # Keep the real constructor and ctypes IDs. Unused layers need names
                # only, so give each a single F32 word from the read-only mapping.
                subset = {k: (store.tensors[k] if k.startswith(("blk.0.", "blk.3.", "output"))
                              else Tensor(k, (1,), 0, 0, 0)) for k in bridge._BANK_NAMES}
                subset.update((k, t) for k, t in store.tensors.items() if k.startswith("blk.3."))
                with patch.object(store, "tensors", subset):
                    bank = enter(bridge.Q6PackedBank(store, gpu))
                    dense = bridge._Dense(store, bank)
                    stack.callback(dense.clear)
                gdn, post = (enter(bridge.Q6ExpertLayer(store, cpu, i)) for i in (0, 3))
                self.exercise(bank, gdn, post)
                self.short_scan(bank, dense, gdn, post)
            self.assertEqual(store.leases, 0)
            for b in (gpu, cpu):
                self.assertFalse(b.children or b.arena)
            q6.verify_release(q6.release(store, [gpu, cpu]))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), SHA)

    def short_scan(self, bank, dense, gdn, post):
        # No layer 1 in this topology. Only its state layout and device are needed.
        ple = SimpleNamespace(cfg=bank.store.ple_config(), device=bank.backend.device)
        resident = SimpleNamespace(bank=bank, dense=dense)
        qsa = {3: Qwen4QSA.from_resident(resident, layer=3, max_seq_len=16)}
        with patch.multiple(engine, _GDN=(0,), _QSA=(3,)), \
                engine.Qwen4Q6Model(bank.store, bank, ple, qsa, "static-b", True) as model:
            model.experts.update({0: gdn, 3: post})
            report = {}
            perf.cache_scan(model, [2, 7, 4], 3, lambda: perf.sample(gdn.backend, bank.backend), report)
            self.assertEqual((report["round2_graph_delta"], report["round3_graph_delta"]), (0, 0))
            self.assertTrue(report["graphs_stable"])
            a, b = model.new_state(), model.new_state()
            model.fast_dispatch = False
            ref = model.generate([2], a, forced_tokens=[7, 4, 1])
            model.fast_dispatch = True
            result = model.generate([2], b, forced_tokens=[7, 4, 1])
            self.assertEqual(result["forced_trace"], ref["forced_trace"])
            self.state_equal(b, a)

    def exercise(self, bank, gdn, post):
        device = bank.backend.device
        x = torch.linspace(-1, 1, 8192, device=device).view(1, 4, 2048)
        conv = x.new_zeros(8192, 3)
        rec = x.new_zeros(32, 128, 128)
        ids = (bank.gdn_ids[0], bank.qsa_post_ids[3])
        saved = tuple(map(bytes, ids))
        lib = bank.backend.lib
        with patch.object(lib, "q6_gdn_moe_layer", wraps=lib.q6_gdn_moe_layer) as g, \
                patch.object(lib, "q6_qsa_post_moe_layer", wraps=lib.q6_qsa_post_moe_layer) as p:
            h, a = bank.gdn_moe_layer(0, gdn, x, conv, rec)
            y, inj = bank.hc_mix(3, h)
            z, b = bank.qsa_post_moe_layer(3, post, h, y, inj)
            logits = bank.head_logits(z)
            counts = [be.info()["graphs"] for be in (bank.backend, gdn.backend)]
            self.assertTrue(all(n > 0 for n in counts))
            for stats in (a, b):
                self.assertEqual(stats.keys(), bridge.Stats().as_dict().keys())
                self.assertEqual(stats["calls"], 1)
            for enabled in (False, True):
                c, r = torch.zeros_like(conv), torch.zeros_like(rec)
                first, last, dest = (torch.full_like(t, float("nan")) for t in (h, z, logits))
                pair = x.new_full((1, 2052), float("nan"))
                mixed, inject = pair[:, :2048], pair[:, 2048:]
                out, gs = bank.gdn_moe_layer(0, gdn, x, c, r, out=first, return_stats=enabled)
                m, i = bank.hc_mix(3, out, mixed=mixed, inject=inject)
                result, ps = bank.qsa_post_moe_layer(3, post, out, m, i, out=last, return_stats=enabled)
                scores = bank.head_logits(result, out=dest)
                for got, buf, ref in ((out, first, h), (m, mixed, y), (i, inject, inj),
                                      (result, last, z), (scores, dest, logits)):
                    self.assertIs(got, buf)
                    self.assertTrue(torch.isfinite(got).all())
                    exact(got, ref)
                for actual, expected in ((c, conv), (r, rec)):
                    self.assertTrue(torch.isfinite(actual).all())
                    self.assertGreater(actual.count_nonzero().item(), 0)
                    exact(actual, expected)
                for spy, stats, obj in ((g, gs, ids[0]), (p, ps, ids[1])):
                    args = spy.call_args.args
                    self.assertIs(args[4], spy.call_args_list[0].args[4])
                    self.assertEqual(C.cast(args[4], C.c_void_p).value, C.addressof(obj))
                    self.assertEqual(args[-1] is not None, enabled)
                    if enabled:
                        self.assertEqual(stats["calls"], 1)
                    else:
                        self.assertIsNone(stats)
                self.assertEqual(tuple(map(bytes, ids)), saved)
                self.assertEqual([be.info()["graphs"] for be in (bank.backend, gdn.backend)], counts)


class TensorBank(bridge.Q6PackedBank):
    """Deterministic arithmetic in place of the native kernels for model tests."""
    def __init__(self, device):
        self.backend = SimpleNamespace(device=torch.device(device))
        self.ts = {"output.weight": SimpleNamespace(dims=(2048, 32))}
        self.calls = []

    def live(self):
        pass

    def put(self, op, out, value, *inputs):
        self.calls.append((op, None if out is None else out.data_ptr()))
        if out is None:
            return value
        self._tensor(out, value.shape)
        if any(bridge._overlap(t, out) for t in inputs):
            raise AssertionError(f"{op} clobbers a live tensor")
        return out.copy_(value)

    def linear(self, name, x):
        self.calls.append((name, None))
        return x[:, :32].contiguous() if name == "q" else x.repeat(1, 128) * .125

    def hc_mix(self, layer, h, kind, *, mixed=None, inject=None):
        m = self.put("mixed", mixed, h.mean(1), h)
        i = self.put("inject", inject, h.mean(2), h, m)
        return m, i

    def layer(self, name, out, stats, value, *inputs):
        self.calls.append(("stats", stats))
        data = bridge.Stats(compute_ms=2., calls=1, hits=8).as_dict() if stats else None
        return self.put(name, out, value, *inputs), data

    def gdn_moe_layer(self, i, experts, h, conv, rec, *, cancel=None, out=None, return_stats=True):
        conv.add_(h.mean())
        rec.add_(h[0, 0, 0])
        value = h + .01 * (conv[0, 0] + rec[0, 0, 0] + i)
        return self.layer("gdn", out, return_stats, value, h, conv, rec)

    def qsa_post_moe_layer(self, i, experts, h, y, inj, *, cancel=None, out=None, return_stats=True):
        value = h + y[:, None] * (1 + inj[..., None])
        return self.layer("post", out, return_stats, value, h, y, inj)

    def head_logits(self, h, *, out=None):
        return self.put("head", out, h.mean(1)[:, :32].contiguous(), h)


def small_model(device="cpu", legacy=False):
    rng = torch.Generator().manual_seed(142)
    emb = torch.randn(32, 2048, generator=rng).bfloat16()
    store = SimpleNamespace(ple_reads=0, read_bytes=0, inputs=[])

    def lookup(name, ids):
        if name != "token_embd.weight" or not 1 <= len(ids) <= 128:
            raise ValueError("Bad lookup")
        store.inputs.append(tuple(ids))
        data = emb[ids].view(torch.uint8).numpy().tobytes()
        store.read_bytes += len(data)
        return data

    store.lookup = lookup
    cfg = PLEConfig(3, 2, 4, 31, 512, 4, 2048, (7, 11, 13), (0, 7, 18, 31), (7, 11, 13, 17))
    table = torch.randn(48, 512, generator=rng).to(device)
    ple = Qwen4PLE(cfg, lambda rows: table[rows].reshape(-1, 2048), lambda x: x.repeat(1, 4),
                   lambda x: x * .25, *[torch.ones(8192, device=device) for _ in range(3)],
                   torch.full((8192, 4), .05, device=device))
    cfg = QSAConfig(num_heads=2, num_kv_heads=1, head_dim=8, rotary_dim=8, indexer_head_dim=8,
                    indexer_n_head=2, indexer_top_k=8, max_seq_len=32, compact_index_raw=True)
    bank = TensorBank(device)
    if legacy:
        old = TinyBank(store)
        old.linear = bank.linear
        bank = old

    def packed(key):
        return partial(_packed_linear, partial(bank.linear, key), max_batch=256)

    qsa = {i: Qwen4QSA(cfg, packed("q"), lambda x: x[:, :8], lambda x: x[:, 8:16], packed("o"),
                       lambda x: x[:, :16], lambda x: x[:, :8],
                       *[torch.ones(8, device=device) for _ in range(4)]) for i in engine._QSA}
    model = engine.Qwen4Q6Model(store, bank, ple, qsa, "static-b", True)
    model.experts.update(dict.fromkeys(sorted(engine._GDN + engine._QSA)))
    return model


class DispatchTests(StateChecks):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        # Shrink only the topology. Keep the production state, PLE, attention and transactions.
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.multiple(engine, _GDN=(0, 1, 2), _QSA=(3, 7)))
        self.model = stack.enter_context(small_model())
        self.bank = self.model.bank

    def test_bool_at_construction_assignment_and_resident_entry(self):
        cls = engine.Qwen4Q6Model
        self.assertIs(self.model.fast_dispatch, True)
        for value in NON_BOOLS:
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "fast_dispatch"):
                    cls(None, None, None, {}, "static-b", True, fast_dispatch=value)
                with self.assertRaisesRegex(TypeError, "fast_dispatch"):
                    cls.from_resident(None, None, None, None, fast_dispatch=value)
                with self.assertRaisesRegex(TypeError, "fast_dispatch"):
                    self.model.fast_dispatch = value
                self.assertIs(self.model.fast_dispatch, True)

    def test_embed_single_multi_and_lookup_limit(self):
        model = self.model
        ids = torch.arange(129, dtype=torch.int32) % 31
        expected = model._embed(ids)
        self.assertEqual(list(map(len, model._store.inputs)), [128, 1])
        for fast in (True, False):
            model.fast_dispatch = fast
            exact(model._embed(ids), expected)
            for pos in (0, 7, 128):
                exact(model._embed(ids[pos:pos+1]), expected[pos:pos+1])

    def test_ping_pong_and_cpu_ids_match_allocating_path(self):
        m = self.model
        prompt = torch.tensor([9, 2, 1])
        for forced in ([7, 3, 11, 5], None):
            with self.subTest(forced=forced):
                opts = dict(max_new_tokens=4, forced_tokens=forced, prefill_chunk=2)
                m.fast_dispatch = False
                ref = m.new_state()
                baseline = m.generate(prompt, ref, **opts)
                m.fast_dispatch = True
                state = m.new_state()
                m._store.inputs.clear()
                self.bank.calls.clear()
                emitted = []
                with patch.object(m, "_embed", wraps=m._embed) as embed:
                    result = m.generate(prompt, state, on_token=emitted.append, **opts)
                for key in ("tokens", "forced_trace", "stop_reason", "early_eos", "read_bytes"):
                    self.assertEqual(result[key], baseline[key])
                self.assertEqual(emitted, baseline["tokens"])
                self.assertEqual(prompt.tolist(), [9, 2, 1])
                self.assertEqual(m._store.inputs, [(9, 2), (1,)] + [(i,) for i in emitted[:-1]])
                ids = [call.args[0] for call in embed.call_args_list[2:]]
                self.assertEqual(len(ids), 3)
                self.assertEqual(len({t.data_ptr() for t in ids}), 1)
                self.assertEqual((ids[0].device.type, ids[0].dtype), ("cpu", torch.int64))
                self.assertEqual(state.seq_len, 6)
                self.state_equal(state, ref)
                calls = self.bank.calls
                hidden = [ptr for op, ptr in calls if op in ("gdn", "post")]
                a, b = hidden[5:7]
                self.assertEqual(hidden, [None] * 5 + [a, b, a, b, a] * 4)
                addresses = [a, b]
                for name, expected in (("mixed", 8), ("inject", 8), ("head", 4)):
                    used = [ptr for op, ptr in calls if op == name and ptr is not None]
                    self.assertEqual(len(used), expected)
                    self.assertEqual(len(set(used)), 1)
                    addresses.append(used[0])
                self.assertNotIn(None, addresses)
                self.assertEqual(len(set(addresses)), 5)
                self.assertEqual([v for k, v in calls if k == "stats"], [False] * 25)

    def test_public_outputs_and_recorded_nodes_survive_later_steps(self):
        m = self.model
        a, b = m.new_state(), m.new_state()
        held = []
        for ids, opts in (([1, 2], dict(all_logits=True)), ([4], {}),
                          ([5], dict(compute_logits=False)), ([6], dict(record_nodes=True))):
            m.fast_dispatch = False
            ref = m.forward_chunk(ids, a, **opts)
            m.fast_dispatch = True
            result = m.forward_chunk(ids, b, **opts)
            if opts.get("record_nodes"):
                (result, nodes), (ref, expected) = result, ref
                self.assertEqual(set(nodes), {f"l_last-{i}" for i in m.experts} | {"logits"})
                for name, node in nodes.items():
                    exact(node, expected[name])
                    held.append((node, node.clone()))
            exact(result, ref)
            held.append((result, result.clone()))
            self.state_equal(b, a)
        m.generate([7], b, forced_tokens=[1, 2, 4, 6])
        for tensor, before in held:
            exact(tensor, before)

    @unittest.skipUnless(WINDOWS_CUDA, "CUDA events required")
    def test_profile_and_nodes_keep_full_stats(self):
        with small_model("cuda:0") as m:
            state = m.new_state()
            logits, nodes, profile = m.prefill([1, 2, 3], state, prefill_chunk=2,
                                                record_nodes=True, profile=True)
            self.assertEqual(nodes["l_last-3"].shape, (3, 4, 2048))
            self.assertEqual(len(profile["moe_stats"]), 10)
            saved = logits.clone()
            out = m.generate([6], state, forced_tokens=[3, 1, 4], profile=True)
            exact(logits, saved)
            self.assertEqual(len(out["profile"]), 3)
            for trace in out["profile"]:
                self.assertEqual([s["calls"] for s in trace["moe_stats"]], [1] * 5)
            self.assertTrue(all(v is True if k == "stats" else v is None for k, v in m.bank.calls))
            m.fast_dispatch = False
            ref = m.new_state()
            exact(m.prefill([1, 2, 3], ref, prefill_chunk=2), saved)
            baseline = m.generate([6], ref, forced_tokens=[3, 1, 4])
            self.assertEqual(out["forced_trace"], baseline["forced_trace"])
            self.state_equal(state, ref)

    def test_prefix_abort_rollback_and_retry(self):
        m = self.model
        session = m.new_session()
        session.prefill([1, 2])
        saved, version = session.state.clone(), session.state._version
        prompt, tokens = [1, 2, 3], [7, 6, 5, 4]
        for fault, exc in (("callback", RuntimeError), ("cancel", CancelledError), ("vocab", ValueError)):
            event = Event()

            def interrupt(token):
                if token == 6:
                    if fault == "cancel":
                        event.set()
                    elif fault == "callback":
                        raise RuntimeError("callback failure")

            with self.subTest(fault=fault), self.assertRaises(exc):
                session.generate(prompt, cancel=event, on_token=interrupt,
                                 forced_tokens=[7, 6, 32] if fault == "vocab" else tokens)
            self.assertEqual(session.committed_ids, (1, 2))
            self.assertEqual(session.state._version, version)
            self.state_equal(session.state, saved)
        # Fail in QSA after the KV write but before the commit cursor advances.
        with patch.object(m.qsa[7], "proj_o", side_effect=RuntimeError("projection")):
            with self.assertRaisesRegex(RuntimeError, "projection"):
                session.generate(prompt, forced_tokens=tokens)
        self.state_equal(session.state, saved)
        retry = session.generate(prompt, forced_tokens=tokens)
        self.assertTrue(retry["prefix_reused"])
        self.assertEqual(session.committed_ids, tuple(prompt + tokens[:-1]))
        extended = prompt + tokens + [8]
        follow = session.generate(extended, forced_tokens=[3, 2, 1], stop_token_ids=(2,))
        self.assertEqual((follow["tokens"], follow["reused_tokens"], follow["early_eos"]), ([3, 2], 6, True))
        self.assertEqual(session.committed_ids, tuple(extended + [3]))
        m.fast_dispatch = False
        ref = m.new_state()
        m.prefill([1, 2], ref)
        expected = m.generate([3], ref, forced_tokens=tokens)
        next_result = m.generate([4, 8], ref, forced_tokens=[3, 2, 1], stop_token_ids=(2,))
        self.assertEqual(retry["forced_trace"], expected["forced_trace"])
        self.assertEqual(follow["forced_trace"], next_result["forced_trace"])
        self.state_equal(session.state, ref)

    def test_s0_handoff_probes_see_all_decode_boundaries(self):
        m = self.model
        self.bank.ptr = bridge.P(1)
        self.bank.backend.lock = RLock()
        self.bank.backend.lib = Mock(q6_handoff_enable=Mock(return_value=0))
        self.bank.backend.check = self.assertFalse
        self.bank.set_handoff_profile(True)
        with perf.s0.probes(m) as counters:
            m.generate([1], m.new_state(), forced_tokens=[3, 5, 4])
        self.bank.set_handoff_profile(False)
        self.assertEqual(counters["expert_compute_ms"], 30.)
        for name in ("embed_ms", "ple_ms", "qsa_wall_ms", "linear_wall_ms"):
            self.assertGreater(counters[name], 0)
        ops = [op for op, _ in self.bank.calls if op != "stats"]
        attention = ["mixed", "inject", "q", "o", "post"]
        self.assertEqual(ops, (["gdn"] * 3 + attention * 2 + ["head"]) * 3)
        self.assertNotIn("gdn_moe_layer", vars(self.bank))
        self.assertNotIn("qsa_post_moe_layer", vars(self.bank))

    def test_e2_instrument_can_still_aggregate_stats(self):
        # scripts/qwen4_q6.py uses the stable DLL without enabling S0 handoff.
        m, stats = self.model, []
        with ExitStack() as stack:
            q6.instrument(stack, m, {}, stats)
            m.generate([1], m.new_state(), forced_tokens=[3, 5, 4])
        self.assertEqual(len(stats), 15)
        self.assertEqual(q6.moe_totals(stats)["calls"], 15)

    def test_legacy_bank_and_wrapped_mock_without_new_keywords(self):
        for wrapped, targets in ((False, [3, 1, 4]), (True, [3, 1, 4]), (True, [3])):
            with self.subTest(wrapped=wrapped, targets=targets), small_model(legacy=True) as m:
                if wrapped:
                    # unittest.mock gives a spec'd mock its spec's __class__.
                    old = m.bank
                    m.bank = Mock(spec=bridge.Q6PackedBank, wraps=old, backend=old.backend)
                a, b = m.new_state(), m.new_state()
                m.fast_dispatch = False
                ref = m.generate([2], a, forced_tokens=targets)
                m.fast_dispatch = True
                result = m.generate([2], b, forced_tokens=targets)
                self.assertEqual(result["forced_trace"], ref["forced_trace"])
                self.state_equal(b, a)


class BenchmarkTests(unittest.TestCase):
    def test_abba_hot_steps_exclude_decode_callback_and_warmup(self):
        class Clock(TimedModel):
            def generate(self, *args, **kwargs):
                arms.append("B" if self.fast_dispatch else "A")
                return super().generate(*args, **kwargs)

        args = SimpleNamespace(warmup=1, repeats=2, cases=["513"], fixed_all=False,
                               max_len=1024, prefill_chunk=128)
        arms, report = [], {}
        model = Clock([95] * 4 + [30, 26, 28, 32] * 2, callback_ms=80)
        model.fast_dispatch = True
        bench = perf.s0.Experiment(args, model, model, {"513": list(range(513))}, {})
        with patch.object(perf.s0, "perf_counter_ns", lambda: model.ns):
            perf.run_ab(args, bench, report)
        self.assertTrue(model.fast_dispatch)
        self.assertEqual("".join(arms), "ABBA" * 3)
        case = report["cases"]["513"]
        rows = case["requests"]
        self.assertEqual([r["arm"] for r in rows], arms)
        self.assertEqual([r["cycle"] for r in rows], [1] * 4 + [2] * 4 + [3] * 4)
        self.assertEqual([r["phase"] for r in rows], ["warmup"] * 4 + ["hot"] * 8)
        self.assertEqual(rows[4]["decode_step_ms"], [30.] * 63)
        self.assertEqual(rows[4]["total_ms"], 1 + 64 * 30 + 65 * 80)
        for name, median in (("A", 31), ("B", 27)):
            stats = case[name]["decode_step_ms"]
            self.assertEqual((stats["count"], stats["median"]), (4 * 63, median))
        self.assertEqual(case["delta_ms"], -4)
        self.assertIs(report["gate_pass"], True)

    def test_half_millisecond_gate_at_nanosecond_resolution(self):
        args = SimpleNamespace(warmup=0, repeats=1, cases=["513"], fixed_all=False,
                               max_len=1024, prefill_chunk=128)
        for saving in (499999, 500000, 500001):
            with self.subTest(saving_ns=saving):
                a, b = 32000001, 32000001 - saving
                model = TimedModel([a / 1e6, b / 1e6, b / 1e6, a / 1e6])
                model.fast_dispatch = False
                bench = perf.s0.Experiment(args, model, model, {"513": [1] * 513}, {})
                report = {}
                with patch.object(perf.s0, "perf_counter_ns", lambda: model.ns):
                    perf.run_ab(args, bench, report)
                self.assertIs(report["gate_pass"], saving >= 500000, report["cases"]["513"]["delta_ms"])
                self.assertIs(report["cases"]["513"]["gate_pass"], saving >= 500000)

    def test_equal_text_different_tokens_and_failed_task_both_reject(self):
        class Transcript(TimedModel):
            def generate(self, *a, on_token, **kw):
                self.requests += 1
                tokens = [2 if drift and self.requests == 2 else 1, 7]
                for token in tokens:
                    self._run(11 if self.fast_dispatch else 12)
                    on_token(token)
                return dict(tokens=tokens, stop_reason="eos")

            def decode(self, tokens, **kw):
                return "中文" if drift or self.requests != 7 else "invalid"

        args = SimpleNamespace(warmup=1, repeats=1, cases=["zh"], fixed_all=False,
                               max_len=1024, prefill_chunk=128)
        for drift in (True, False):
            with self.subTest(token_drift=drift):
                model = Transcript([])
                model.fast_dispatch = True
                ref = dict(tokens=[1, 7], text="中文")
                bench = perf.s0.Experiment(args, model, model, {"zh": [1]}, {"zh": ref})
                report = {}
                with patch.object(perf.s0, "perf_counter_ns", lambda: model.ns):
                    with self.assertRaisesRegex(ValueError, "Token mismatch|quality"):
                        perf.run_ab(args, bench, report)
                self.assertIs(model.fast_dispatch, True)
                self.assertIs(report["tokens_equal"], not drift)
                self.assertIs(report["quality_pass"], drift)
                self.assertIs(report["gate_pass"], False)

    def test_invalid_measurement_and_interruption_restore_dispatch(self):
        args = SimpleNamespace(warmup=0, repeats=1, cases=["code"])
        model = SimpleNamespace(fast_dispatch=False)
        for steps in ([], [0.], [-1.], None):
            def request(case, phase):
                if steps is None and model.fast_dispatch:
                    raise RuntimeError("interrupted B")
                return dict(phase=phase, tokens=[3], task_pass=True,
                            decode_step_ms=steps, decode_tok_s=None)

            bench = SimpleNamespace(model=model, request=request)
            with self.subTest(steps=steps), self.assertRaises(RuntimeError if steps is None else ValueError):
                perf.run_ab(args, bench, {})
            self.assertIs(model.fast_dispatch, False)


class ScanModel:
    def __init__(self):
        self.calls = []
        self.resets = 0

    def new_state(self):
        return self

    def reset(self):
        self.resets += 1
        self.seq_len = 0

    def prefill(self, ids, state, *, prefill_chunk):
        self.calls.append((list(ids), prefill_chunk))
        state.seq_len += len(ids)


class ScanTests(unittest.TestCase):
    def test_exact_unpadded_tails_in_all_three_orders(self):
        for limit in (1, 19, 128):
            with self.subTest(limit=limit):
                model, report = ScanModel(), {}
                ids = [3 * i + 11 for i in range(513)]
                forward = list(range(1, limit + 1))
                shuffled = forward.copy()
                random.Random(42).shuffle(shuffled)
                orders = [forward, forward[::-1], shuffled]

                def sample():
                    n = len(model.calls)
                    return dict(cpu_graphs=min(n, limit), gpu_graphs=2 * min(n, limit),
                                working_set=n * perf.MIB, commit_avail=(1000 - n) * perf.MIB,
                                gpu_used_mib=3 * n)

                perf.cache_scan(model, ids, limit, sample, report)
                self.assertEqual(model.calls, [(ids[:n], 128) for order in orders for n in order])
                self.assertEqual(model.resets, limit * 3)
                self.assertEqual([r["order"] for r in report["rounds"]], orders)
                for row, order in zip(report["rounds"], orders):
                    indices = sorted({1, limit, *range(16, limit + 1, 16)})
                    self.assertEqual([(s["index"], s["tail"]) for s in row["samples"]],
                                     [(i, order[i-1]) for i in indices])
                self.assertIs(report["graphs_stable"], True)
                for k in ("round2_graph_delta", "round3_graph_delta"):
                    self.assertEqual(report[k], 0)
                self.assertEqual((report["working_set_delta_mib"], report["commit_delta_mib"],
                                  report["vram_delta_mib"]), (limit, limit, 3 * limit))

    def test_opposite_graph_deltas_and_late_growth(self):
        for values, expected in (([(2, 4), (3, 3), (3, 3)], (2, 0)),
                                 ([(2, 4), (2, 4), (2, 5)], (0, 1))):
            samples = iter(dict(cpu_graphs=c, gpu_graphs=g, working_set=0, commit_avail=0,
                                gpu_used_mib=0) for c, g in values)
            report = {}
            perf.cache_scan(ScanModel(), [42], 1, lambda: next(samples), report)
            self.assertEqual((report["round2_graph_delta"], report["round3_graph_delta"]), expected)
            self.assertIs(report["graphs_stable"], False)

    def test_bounds_and_wrong_state_length(self):
        model = ScanModel()
        for n, count in ((0, 1), (129, 129), (2, 1)):
            with self.subTest(n=n), self.assertRaises(ValueError):
                perf.cache_scan(model, [1] * count, n, dict, {})
        self.assertFalse(model.calls)
        model.prefill = lambda *a, **kw: None
        with self.assertRaisesRegex(ValueError, "sequence length"):
            perf.cache_scan(model, [1], 1, dict, {})


class RunnerTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.enter = stack.enter_context
        self.root = Path(self.enter(TemporaryDirectory()))
        self.enter(patch.object(q6, "command", return_value="test"))
        self.enter(patch.object(perf.s0, "gpu_info", return_value=dict(free_mib=100, total_mib=200)))

    def args(self, mode="cache-scan", *opts):
        return perf.build_parser().parse_args([
            "--mode", mode, "--out", str(self.root / "result"), "--runs", str(self.root / "runs"),
            "--dll-dir", str(self.root), *opts])

    def test_invalid_options_and_exclusive_output(self):
        for key, value in (("--cases", "zh, zh"), ("--cases", "other"), ("--cases", ""),
                           ("--warmup", "-1"), ("--repeats", "0"), ("--max-tail", "0"),
                           ("--max-tail", "129")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                perf.main(self.args("ab", key, value))
        args = self.args()
        args.out.mkdir()
        report = args.out / "report.json"
        report.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            perf.main(args)
        self.assertEqual(list(args.out.iterdir()), [report])
        self.assertEqual(report.read_bytes(), b"preserve")

    def test_corrupt_stable_rejected_before_metadata(self):
        self.assertEqual(perf.cli.BRIDGE_SHA256[STABLE], SHA)
        args = self.args()
        with patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "read_bytes", return_value=b"broken") as read, \
                patch.object(perf.cli, "load_metadata") as metadata:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                perf.main(args)
            read.assert_called_once()
            metadata.assert_not_called()
        report = json.loads((args.out / "report.json").read_bytes())
        self.assertEqual(report["status"], "FAIL")
        self.assertIn(SHA, report["error"])
        self.assertIn(hashlib.sha256(b"broken").hexdigest(), report["error"])

    def run_engine(self, mode, fault=None):
        args = self.args(mode, "--cases", "513", "--max-tail", "3", "--warmup", "0", "--repeats", "1")
        args.out = self.root / (mode + str(fault))
        path = args.dll_dir / STABLE
        store = SimpleNamespace(leases=0)
        clock = TimedModel([12, 10, 10, 12], fail_at=2 if fault == "decode" else None)
        clock.fast_dispatch = False
        model = ScanModel() if mode == "cache-scan" else clock
        snapshot = dict(working_set=1000, process_peak_working_set=2000, host=10000, commit=5000,
                        torch_live=0, torch_reserved=0)

        def info():
            n = len(model.calls)
            if fault == "sample" and n == 4:
                raise RuntimeError("sampling error")
            return dict(graphs=n if fault == "growth" else min(n, 3), peak=128)

        def load(stack, weights, spec, options, **kw):
            self.assertEqual((options.binary, options.expert_policy, options.prefill_chunk),
                             (STABLE, "static-b", 128))
            options.dll_path = path
            options.dll_sha256 = "changed" if fault == "digest" else SHA
            weights.leases = 40
            stack.callback(setattr, weights, "leases", 0)
            backends = [SimpleNamespace(children={1}, arena=True, info=info) for _ in range(2)]
            for backend in backends:
                stack.callback(backend.children.clear)
                if fault != "leak":
                    stack.callback(setattr, backend, "arena", None)
            return model, *backends

        # Stand in for the full-model loader and OS/GPU telemetry. Exercise real
        # ExitStack unwinding, release/verify_release, report writing and drivers.
        with ExitStack() as stack:
            enter = stack.enter_context
            check = enter(patch.object(perf.cli, "verify_bridge_binary", return_value=(path, SHA)))
            enter(patch.object(perf.cli, "load_metadata", return_value=(None, clock)))
            enter(patch.object(perf.cli, "load_model", load))
            enter(patch.object(q6.q5, "build_length_prompt", return_value=list(range(513))))
            enter(patch.object(q6.q5, "frozen_cases", return_value=({}, {})))
            enter(patch.object(perf.s0, "perf_counter_ns", lambda: clock.ns))
            enter(patch.object(q6, "WeightStore", return_value=nullcontext(store)))
            enter(patch.multiple(q6, torch=Mock(), C=SimpleNamespace(), snapshot=lambda: snapshot))
            errors = {"sample": (RuntimeError, "sampling error"), "decode": (RuntimeError, "injected"),
                      "digest": (ValueError, "Bridge changed"), "leak": (ValueError, "Unreleased")}
            with self.assertRaisesRegex(*errors[fault]) if fault in errors else nullcontext():
                perf.main(args)
            check.assert_called_once_with(args.dll_dir, STABLE)
        report = json.loads((args.out / "report.json").read_bytes())
        self.assertIs(clock.fast_dispatch, False)
        self.assertEqual(report["dll_sha256"], SHA)
        for stage in ("initial", "released"):
            for key in ("leases", "children", "arenas", "torch_live"):
                expected = 2 if (stage, key, fault) == ("released", "arenas", "leak") else 0
                self.assertEqual(report[stage][key], expected)
        if fault in errors:
            self.assertIn(errors[fault][1], report["error"])
            self.assertEqual(report["status"], "FAIL")
        else:
            self.assertEqual(report["status"], "GATE_MISSED" if fault == "growth" else "PASS")

    def test_scan_reports_and_cleans_up_on_failure(self):
        for fault in (None, "sample", "growth", "digest", "leak"):
            with self.subTest(fault=fault):
                self.run_engine("cache-scan", fault)

    def test_ab_reports_and_cleans_up_on_failure(self):
        for fault in (None, "decode"):
            with self.subTest(fault=fault):
                self.run_engine("ab", fault)
