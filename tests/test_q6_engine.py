"""WP-B2 engine contracts and Windows CUDA comparison against the Q5 CLI."""
from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from nanovllm.layers.ple import PLEConfig, Qwen4PLE
from nanovllm.layers.qsa import QSAConfig, Qwen4QSA
from nanovllm.models.qwen4_moe import Qwen4TextModel
from nanovllm.models.qwen4_q6 import Qwen4Q6Model, _expert_budgets
from nanovllm.qwen4_config import Qwen4Spec
from nanovllm.weights.manifest import WeightStore
from nanovllm.weights.q6_bridge import Q6Backend, Q6ExpertLayer, Q6Resident
from scripts import qwen4_cli as cli
from scripts.qwen4_q5 import frozen_cases, guardrails
from scripts.qwen4_q2 import memory

MODEL = os.getenv("Q4_MODEL_DIR")
MIB = 1024**2
SPEC = Qwen4Spec(("GDN", "GDN", "GDN", "QSA") * 10, 256, 8, 512, (2,))
GPU_POLICIES = ("static-gpu-layers", "dynamic-cache")
CUDA = "cuda:0"


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def check_state(test, actual, expected):
    test.assertEqual(actual.seq_len, expected.seq_len)
    for group in ("gdn", "ple", "qsa"):
        layers = getattr(actual, group)
        reference = getattr(expected, group)
        test.assertEqual(layers.keys(), reference.keys())
        for index, layer in layers.items():
            other = reference[index]
            test.assertEqual(vars(layer).keys(), vars(other).keys())
            for key, value in vars(layer).items():
                if isinstance(value, torch.Tensor):
                    exact(value, getattr(other, key))
                else:
                    test.assertEqual(value, getattr(other, key))


class CliTests(unittest.TestCase):
    def parse(self, *options):
        args = cli.build_parser().parse_args(["--ids", "16,10", *options])
        self.assertEqual(cli.validate_args(args), [[16, 10]])
        return args

    def test_defaults_and_policies(self):
        default = self.parse()
        self.assertEqual((default.engine_mode, default.binary, default.prefill_chunk,
                          default.expert_policy, default.cache_mib),
                         ("q5", "q5_bridge.dll", 128, "static-b", 0))
        self.assertEqual(guardrails(), ["--enable-mtp", "--image", "--video", "--cache-mib 64",
                                       "--expert-policy gpu-cache", "--max-len 2048"])
        for policy in ("static-b", *GPU_POLICIES):
            for cache in ((0,) if policy == "static-b" else (1, 2048)):
                for chunk in (1, 128, 129, 256):
                    args = self.parse("--engine-mode", "q6", "--expert-policy", policy,
                                      "--cache-mib", str(cache), "--prefill-chunk", str(chunk))
                    self.assertEqual((args.binary, args.expert_policy, args.cache_mib,
                                      args.prefill_chunk), ("q6_bridge.dll", policy, cache, chunk))
        self.assertEqual(self.parse("--binary", "custom.dll", "--engine-mode", "q6").binary,
                         "custom.dll")

    def test_rejections(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "diag.jsonl"
            self.parse("--engine-mode", "q6", "--diag-log", str(path))
            path.touch()
            invalid = [
                ["--enable-mtp"], ["--image"], ["--video", "v.mp4"], ["--max-len", "32769"],
                ["--expert-policy", "gpu-cache"], ["--cache-mib", "1"],
                ["--prefill-chunk", "0"], ["--prefill-chunk", "257"],
                ["--diag-log", str(path)], ["--diag-log", tmp],
                ["--diag-log", str(path / "missing" / "log")],
                ["--binary", "../q6_bridge.dll"], ["--ids", "248053"],
            ]
            for policy in GPU_POLICIES:
                invalid.append(["--expert-policy", policy, "--cache-mib", "1", "--max-len", "2048"])
                for cache in ("-1", "0", "2049"):
                    invalid.append(["--expert-policy", policy, "--cache-mib", cache])
            for options in invalid:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    self.parse("--engine-mode", "q6", *options)
        for options in (["--max-len", "2048"], ["--prefill-chunk", "129"],
                        ["--expert-policy", "dynamic-cache", "--cache-mib", "512"],
                        ["--expert-policy", "static-gpu-layers", "--cache-mib", "512"]):
            with self.assertRaises(ValueError):
                self.parse(*options)


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.store = SimpleNamespace(tensors={})
        for i in range(40):
            for part in ("gate", "up", "down"):
                self.store.tensors[f"blk.{i}.ffn_{part}_exps.weight"] = SimpleNamespace(
                    expert_stride=1024 if part != "down" else 2048)

    def test_capacity_and_layer_order(self):
        budget = _expert_budgets
        self.assertEqual(budget(self.store, "static-b", 0), {})
        self.assertEqual(budget(self.store, "static-gpu-layers", 1), {0: MIB})
        self.assertEqual(budget(self.store, "dynamic-cache", 2), {i: 2*MIB//40 for i in range(40)})
        for policy in GPU_POLICIES:
            self.assertEqual(budget(self.store, policy, 2048), {i: MIB for i in range(40)})
        self.store.tensors["blk.0.ffn_down_exps.weight"].expert_stride = 4096
        self.assertEqual(budget(self.store, "static-gpu-layers", 1), {1: MIB})
        self.store.tensors["blk.39.ffn_down_exps.weight"].expert_stride = MIB
        with self.assertRaisesRegex(ValueError, "blk.39"):
            budget(self.store, "dynamic-cache", 2)

    def test_invalid_budgets(self):
        for name, size in (("static-b", 1), ("gpu-cache", 512), ("", 0), (None, 0),
                           ("dynamic-cache", 1)):
            with self.assertRaises(ValueError):
                _expert_budgets(self.store, name, size)
        for name in GPU_POLICIES:
            for size in (False, True, 0, -1, 2049, 1.0, "512", None):
                with self.subTest(name=name, size=size), self.assertRaises(ValueError):
                    _expert_budgets(self.store, name, size)
        for tensor in self.store.tensors.values():
            tensor.expert_stride += 1
        with self.assertRaisesRegex(ValueError, "one full expert layer"):
            _expert_budgets(self.store, "static-gpu-layers", 1)


class TinyBank:
    """Small deterministic tensor operations at the native boundary for CPU-only tests."""
    def __init__(self, store):
        self.store = store
        self.backend = SimpleNamespace(device=torch.device("cpu"))
        self.calls = []
        self.fail_at = None
        self.nonfinite = False

    def live(self):
        pass

    def gdn_moe_layer(self, i, experts, hidden, conv, rec, *, cancel):
        conv.add_(hidden.mean())
        rec.add_(hidden.sum())
        return self.advance(i, hidden)

    def hc_mix(self, i, hidden, kind):
        return hidden.mean(1), hidden.new_ones(len(hidden), 2)

    def qsa_post_moe_layer(self, i, experts, hidden, y, inject, *, cancel):
        return self.advance(i, hidden + y[:, None, :])

    def advance(self, i, hidden):
        self.calls.append((i, len(hidden)))
        if len(self.calls) == self.fail_at:
            raise RuntimeError("injected layer failure")
        return hidden + (i + 1) / 1000, {"calls": 1, "layer": i}

    def head_logits(self, hidden):
        logits = hidden.mean(1)
        if self.nonfinite:
            logits[-1, 0] = float("nan")
        return logits


class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        rng = torch.Generator().manual_seed(42)

        def weight(*shape):
            return torch.randn(*shape, generator=rng) * 0.05

        def linear(n, m):
            w = weight(m, n)
            return lambda x: F.linear(x, w)

        cfg = PLEConfig(3, 2, 4, 31, 8, 2, 32, (7, 11, 13),
                        (0, 7, 18, 31), (7, 11, 13, 17))
        table = weight(48, 8)
        ple = Qwen4PLE(cfg, lambda rows: table[rows].reshape(-1, 32), linear(32, 64),
                       linear(32, 32), *[torch.ones(64) for _ in range(3)], weight(64, 4))
        cfg = QSAConfig(hidden_size=32, num_heads=4, num_kv_heads=2, head_dim=8,
                        rotary_dim=8, indexer_head_dim=8, indexer_n_head=2,
                        max_seq_len=300, kv_dtype=torch.float32)
        qsa = {i: Qwen4QSA(cfg, linear(32, 64), linear(32, 16), linear(32, 16),
                           linear(32, 32), linear(32, 16), linear(32, 8),
                           *[torch.ones(8) for _ in range(4)]) for i in range(3, 40, 4)}
        embedding = weight(32, 32).bfloat16()
        store = SimpleNamespace(read_bytes=0, ple_reads=0)

        def lookup(name, ids):
            self.assertEqual(name, "token_embd.weight")
            self.assertLessEqual(len(ids), 128)
            raw = embedding[ids].view(torch.uint8).numpy().tobytes()
            store.read_bytes += len(raw)
            return raw

        store.lookup = lookup
        self.bank = TinyBank(store)
        self.model = Qwen4Q6Model(store, self.bank, ple, qsa, "static-b", True)
        self.model.experts.update(dict.fromkeys(range(40)))
        self.addCleanup(self.model.close)
        self.state = self.model.new_state()
        self.model.forward_chunk([2, 4, 6, 8], self.state)
        self.bank.calls.clear()

    def test_chunk_and_nodes(self):
        ids = [i % 32 for i in range(257)]
        before = self.state.clone()
        logits, nodes = self.model.prefill(ids, self.state, prefill_chunk=256, record_nodes=True)
        self.assertEqual(self.bank.calls, [(i, n) for n in (256, 1) for i in range(40)])
        self.assertEqual(self.state.seq_len, 261)
        self.assertEqual(set(nodes), {"logits", *(f"l_last-{i}" for i in range(40))})
        self.assertIs(nodes["logits"], logits)
        for i in range(40):
            self.assertEqual(nodes[f"l_last-{i}"].shape, (257, 2, 32))
        all_logits = self.model.forward_chunk(ids[:256], before, all_logits=True)
        exact(all_logits, nodes["l_last-39"][:256].mean(1))
        exact(logits, self.model.forward_chunk(ids[-1:], before))
        check_state(self, self.state, before)
        for size in (0, -1, 257, True, 1.5):
            for fn in (self.model.prefill, self.model.generate):
                with self.assertRaises(ValueError):
                    fn([1], self.state, prefill_chunk=size)
        with self.assertRaises(ValueError):
            self.model.forward_chunk(ids, self.state)
        with self.assertRaises(ValueError):
            self.model.prefill(ids[:40], self.state)
        check_state(self, self.state, before)

    def test_invalid_state_and_forward_options(self):
        for options in ({"gdn_mode": "recurrent"}, {"chunk_size": 32}):
            with self.assertRaises(ValueError):
                self.model.forward_chunk([1], self.state, **options)
        for ids in ([], [-1], [1.5], [[1]], [True]):
            with self.assertRaises(ValueError):
                self.model.forward_chunk(ids, self.state)
        for group in ("gdn", "qsa", "ple"):
            invalid = self.state.clone()
            getattr(invalid, group).popitem()
            with self.assertRaises(ValueError):
                self.model.prefill([1], invalid)
        invalid = self.state.clone()
        invalid.qsa[39].seq_len -= 1
        with self.assertRaisesRegex(ValueError, "sequence length"):
            self.model.generate([1], invalid)
        self.assertEqual(self.bank.calls, [])
        self.assertEqual(self.state.seq_len, 4)

    def test_rollback_after_mutation(self):
        before = self.state.clone()
        original = vars(self.state)
        gdn, ple, qsa = self.state.gdn, self.state.ple, self.state.qsa
        for method, ids, options, fail_at in (
                ("forward_chunk", [3, 5], {}, 21),
                ("prefill", [3, 5], {"prefill_chunk": 1}, 61),
                ("generate", [3, 5], {"max_new_tokens": 3}, 61)):
            for error in (RuntimeError, CancelledError):
                with self.subTest(method=method, error=error):
                    self.bank.calls.clear()
                    self.bank.fail_at = fail_at if error is RuntimeError else None
                    cancel = SimpleNamespace(is_set=lambda: len(self.bank.calls) >= fail_at)
                    with self.assertRaises(error):
                        getattr(self.model, method)(ids, self.state, cancel=cancel, **options)
                    self.assertEqual(len(self.bank.calls), fail_at)
                    self.assertIs(vars(self.state), original)
                    self.assertIs(self.state.gdn, gdn)
                    self.assertIs(self.state.ple, ple)
                    self.assertIs(self.state.qsa, qsa)
                    check_state(self, self.state, before)
        self.bank.fail_at = None
        self.model.forward_chunk([3], self.state)
        self.assertIs(vars(self.state), original)
        self.assertIsNot(self.state.gdn, gdn)
        self.assertIsNot(self.state.ple, ple)
        self.assertIs(self.state.qsa, qsa)
        self.assertTrue(all(s.seq_len == 5 for s in qsa.values()))
        self.assertEqual(self.state.seq_len, 5)

    def test_single_terminal_check(self):
        for nonfinite in (False, True):
            self.bank.nonfinite = nonfinite
            state = self.state.clone()
            seen = []
            finite = torch.isfinite

            def observe(tensor):
                seen.append(tensor)
                return finite(tensor)

            with patch.object(torch, "isfinite", observe):
                if nonfinite:
                    with self.assertRaisesRegex(ValueError, "Non-finite"):
                        self.model.prefill([7, 8], state, prefill_chunk=1)
                    check_state(self, state, self.state)
                else:
                    result = self.model.prefill([7, 8], state, prefill_chunk=1)
                    self.assertIs(seen[0], result)
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0].shape, (1, 32))
        self.bank.nonfinite = False
        seen.clear()
        with patch.object(torch, "isfinite", observe):
            result = self.model.forward_chunk([5, 6], self.state, compute_logits=False)
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0], result)
        self.assertEqual(result.shape, (2, 2, 32))

    def test_forced_replay_and_limits(self):
        targets = [7, 3, 11]
        replay = self.state.clone()
        out = self.model.generate([1, 2], self.state, forced_tokens=targets, max_new_tokens=5)
        self.assertEqual((out["tokens"], out["stop_reason"]), (targets, "forced_tokens"))
        self.assertEqual(self.state.seq_len, 8)
        self.assertEqual(len(out["forced_trace"]), 3)
        ids = [1, 2]
        for target, trace in zip(targets, out["forced_trace"]):
            scores = self.model.forward_chunk(ids, replay)[0]
            values, indices = scores.topk(10)
            self.assertEqual(trace, dict(token=target, rank=1 + int((scores > scores[target]).sum()),
                                        gap=float(values[0] - scores[target]),
                                        logit=float(scores[target]),
                                        top10=list(zip(indices.tolist(), values.tolist()))))
            ids = [target]
        check_state(self, self.state, replay)
        for forced in ([-1], [1, 32], [True], [2.5]):
            with self.assertRaises(ValueError):
                self.model.generate([1], self.state, forced_tokens=forced)
            check_state(self, self.state, replay)
        for options in ({"max_new_tokens": -1}, {"max_context": 9}):
            with self.assertRaises(ValueError):
                self.model.generate([1], self.state, **options)
        out = self.model.generate([1], self.state, forced_tokens=targets, stop_token_ids=[3])
        self.assertEqual((out["tokens"], out["stop_reason"], out["early_eos"]),
                         ([7, 3], "eos", True))
        before = self.state.clone()
        for options in ({"forced_tokens": []}, {"max_new_tokens": 0}):
            self.assertEqual(self.model.generate([1], self.state, **options)["tokens"], [])
            check_state(self, self.state, before)
        cancel = Event()
        with self.assertRaises(CancelledError):
            self.model.generate([1], self.state, forced_tokens=[7], cancel=cancel,
                                on_token=lambda token: cancel.set())
        self.assertTrue(cancel.is_set())
        check_state(self, self.state, before)


@unittest.skipUnless(MODEL and os.name == "nt" and torch.cuda.is_available(),
                     "Requires Q4_MODEL_DIR and Windows CUDA")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.path = Path(MODEL).resolve()
        cls.dll = cls.path.parents[2] / "runtime/b13735/win"
        cls.spec, tokenizer = cli.load_metadata(cls.path.parent / "hf-metadata")
        cls.ids = tokenizer.encode("1+1=")
        if cls.spec != SPEC:
            raise AssertionError(cls.spec)
        cls.stack = ExitStack()
        cls.addClassCleanup(cls.stack.close)
        cls.store = cls.stack.enter_context(WeightStore(cls.path, rehash=False))

    def setUp(self):
        self.addCleanup(self.check_release)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

    def check_release(self):
        self.assertEqual(self.store.leases, 0)
        gc.collect()
        torch.cuda.synchronize()
        # PyTorch retains a cuBLAS workspace across calls. Release it before
        # checking the allocator and running test_q6_bridge's clean-start check.
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        self.assertEqual(torch.cuda.memory_allocated(), 0)

    def test_constructor_and_partial_failure(self):
        cpu = self.stack.enter_context(Q6Backend(self.dll, "cpu"))
        gpu = self.stack.enter_context(Q6Backend(self.dll, CUDA))
        expert = self.stack.enter_context(Q6Backend(self.dll, CUDA, scratch_bytes=16*MIB))
        resident = self.stack.enter_context(Q6Resident(self.store, gpu, memory(), length=512))

        def build(**options):
            store = options.pop("store", self.store)
            return Qwen4Q6Model.from_resident(store, options.pop("resident", resident),
                                              options.pop("cpu", cpu), options.pop("spec", self.spec),
                                              **options)

        invalid = [
            dict(store=object()), dict(resident=object()), dict(cpu=gpu), dict(cpu=None),
            dict(fast_qsa=1), dict(max_seq_len=0), dict(kv_dtype=torch.bfloat16),
            dict(spec=replace(SPEC, ple_layers=(1,))), dict(spec=replace(SPEC, top_k=4)),
            dict(spec=replace(SPEC, num_experts=128)), dict(spec=replace(SPEC, layers=SPEC.layers[:-1])),
            dict(expert_policy="gpu-cache"), dict(cache_mib=1),
        ]
        for policy in GPU_POLICIES:
            for backend in (None, cpu, gpu):
                invalid.append(dict(expert_policy=policy, cache_mib=512, gpu_expert_backend=backend))
            for size in (0, 1, 2049, True, 512.0):
                invalid.append(dict(expert_policy=policy, cache_mib=size, gpu_expert_backend=expert))
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                build(**options)
            self.assertFalse(cpu.children or expert.children)
            self.assertEqual(self.store.leases, 0)

        class LostRetention(Q6ExpertLayer):
            def __init__(self, store, backend, layer, budget):
                super().__init__(store, backend, layer, budget)
                if layer == 5:
                    self.retain = 0

        # Inject a failed retention flag after actual native allocation.
        with patch("nanovllm.models.qwen4_q6.Q6ExpertLayer", LostRetention):
            with self.assertRaisesRegex(ValueError, "retain.*blk.5"):
                build(expert_policy="dynamic-cache", cache_mib=512, gpu_expert_backend=expert)
        self.assertFalse(expert.children)
        self.assertEqual(self.store.leases, 0)
        with build(max_seq_len=512, fast_qsa=False) as model:
            self.assertFalse(model.fast_qsa)
            self.assertEqual(self.store.leases, 40)
            self.assertEqual(model.gpu_layers, ())
            self.assertEqual(model.gpu_expert_bytes, 0)
            self.assertEqual(model.expert_slots, dict.fromkeys(range(40), 256))
            self.assertEqual(cpu.children, set(model.experts.values()))
            with self.assertRaises(ValueError):
                model.new_state("cpu")
            handles = tuple(model.experts.values())
        model.close()
        self.assertFalse(cpu.children)
        self.assertTrue(all(not handle.ptr and not handle.arrays for handle in handles))
        self.assertEqual(self.store.leases, 0)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model.new_state()
        resident.close()
        with self.assertRaises(RuntimeError):
            build()

    def load(self, stack, mode, policy):
        options = ["--ids", "1", "--dll-dir", str(self.dll)]
        if mode == "q6":
            options.extend(["--engine-mode", mode, "--expert-policy", policy, "--cache-mib",
                            "0" if policy == "static-b" else "512"])
        args = cli.build_parser().parse_args(options)
        cli.validate_args(args)
        model, cpu, gpu = cli.load_model(stack, self.store, self.spec, args, max_len=512)
        self.assertEqual(self.store.leases, 40)
        self.assertEqual(Path(gpu.lib._name).resolve(), self.dll / f"{mode}_bridge.dll")
        self.assertIsInstance(model, Qwen4TextModel if mode == "q5" else Qwen4Q6Model)
        if mode == "q6":
            self.assertTrue(model.fast_qsa)
            self.assertEqual(model.expert_policy, policy)
            self.assertEqual(model.bank.max_batch, 256)
            self.assertEqual(len(model.experts), 40)
            layers = {"static-b": (), "static-gpu-layers": (0, 1),
                      "dynamic-cache": tuple(range(40))}[policy]
            self.assertEqual(model.gpu_layers, layers)
            self.assertEqual(model.gpu_expert_bytes, sum(model.experts[i].allocated for i in layers))
            self.assertLessEqual(model.gpu_expert_bytes, args.cache_mib * MIB)
            for i, layer in model.experts.items():
                self.assertEqual(layer.backend.gpu, i in layers)
                self.assertIsNot(layer.backend, gpu)
                self.assertEqual(layer.retain, int(i in layers))
                slots = min(256, 512*MIB//40//layer.stride) if policy == "dynamic-cache" else 256
                self.assertEqual(model.expert_slots[i], slots)
                self.assertEqual(layer.slots, slots)
        return model

    def replay(self, model, ids, tokens):
        state = model.new_state()
        steps = []
        for chunk in (ids, *([token] for token in tokens[:-1])):
            logits = model.forward_chunk(chunk, state, all_logits=False)
            self.assertEqual(logits.shape, (1, 248320))
            self.assertTrue(torch.isfinite(logits).all())
            steps.append(logits[0].cpu())
        return torch.stack(steps)

    def check_top10(self, scores, ids, reference):
        self.assertEqual(len(set(ids)), 10)
        self.assertEqual(len(reference), 10)
        self.assertTrue(torch.isfinite(reference).all())
        actual_ids = scores.topk(10).indices.tolist()
        aligned = scores[ids].double()
        reference = reference.double()
        self.assertEqual(actual_ids[0], ids[0])
        self.assertGreaterEqual(len(set(actual_ids).intersection(ids)), 7)
        self.assertGreaterEqual(F.cosine_similarity(aligned, reference, dim=0).item(), 0.99)
        self.assertLessEqual(((aligned - reference).norm() / reference.norm()).item(), 0.15)

    def math_case(self):
        _, tokenizer = cli.load_metadata(self.path.parent / "hf-metadata")
        frozen, refs = frozen_cases(self.path.parents[2] / "runs", tokenizer)
        ids = frozen["math"]
        tokens = [18, 17, 18, 248046]
        self.assertLessEqual(len(ids), 128)
        self.assertEqual(refs["math"]["text"], "323")
        self.assertEqual(refs["math"]["tokens"], tokens)
        with ExitStack() as stack:
            q5 = self.load(stack, "q5", "static-b")
            reference = self.replay(q5, ids, tokens)
            self.assertEqual(reference.argmax(1).tolist(), tokens)
            result = q5.generate(ids, q5.new_state(), stop_token_ids=tokenizer.eos_token_ids)
            self.assertEqual(result["tokens"], tokens)
            self.assertEqual(result["stop_reason"], "eos")
        self.assertEqual(self.store.leases, 0)
        return tokenizer, ids, reference, tokens

    def check_math(self, model, case, policy, attempts):
        tokenizer, ids, reference, tokens = case
        dynamic = policy == "dynamic-cache"
        tv_limit = 0.05 if policy == "static-b" else 0.10
        probabilities = reference.double().softmax(dim=1)
        for attempt in range(attempts):
            with self.subTest(policy=policy, attempt=attempt):
                # Each cold-path check starts with empty expert caches, including
                # the single-position replay and the independent greedy request.
                cold = dynamic and attempt in (0, attempts - 1)
                if cold and attempt:
                    for expert in model.experts.values():
                        expert.reset()
                logits, profile = model.forward_chunk(ids, model.new_state(), all_logits=True,
                                                      profile=True)
                actual = logits.cpu()
                self.assertEqual(actual.shape, (len(ids), 248320))
                self.assertTrue(torch.isfinite(actual).all())
                stats = profile["moe_stats"]
                self.assertEqual(len(stats), 40)
                if policy == "static-gpu-layers":
                    for item in stats[:2]:
                        self.assertGreater(item["hits"], 0)
                        self.assertEqual((item["misses"], item["bytes"]), (0, 0))
                elif dynamic:
                    hits = sum(item["hits"] for item in stats)
                    if cold:
                        self.assertEqual(hits, 0)
                    else:
                        self.assertGreater(hits, 0)
                    self.assertGreater(sum(item["misses"] for item in stats), 0)

                if cold:
                    for expert in model.experts.values():
                        expert.reset()
                replay = self.replay(model, ids, tokens)
                for step, scores in enumerate(replay):
                    with self.subTest(step=step):
                        values, indices = reference[step].topk(10)
                        self.check_top10(scores, indices.tolist(), values)
                        p = scores.double().softmax(dim=0)
                        tv = 0.5 * (p - probabilities[step]).abs().sum().item()
                        self.assertLessEqual(tv, tv_limit)

                if cold:
                    for expert in model.experts.values():
                        expert.reset()
                result = model.generate(ids, model.new_state(), profile=True,
                                        stop_token_ids=tokenizer.eos_token_ids)
                output = result["tokens"]
                self.assertEqual(result["stop_reason"], "eos")
                self.assertEqual(tokenizer.decode(output, skip_special_tokens=True), "323")
                self.assertEqual(output, tokens)
                self.assertEqual(len(result["profile"]), 4)
                for step in result["profile"]:
                    self.assertEqual(len(step["moe_stats"]), 40)
                if dynamic:
                    hits = sum(item["hits"] for item in result["profile"][0]["moe_stats"])
                    if cold:
                        self.assertEqual(hits, 0)
                    else:
                        self.assertGreater(hits, 0)

                if attempt == 0:
                    first_logits, first_replay, first_tokens = actual, replay, output
                else:
                    self.assertEqual(output, first_tokens)
                    if not dynamic or cold:
                        exact(actual, first_logits)
                        exact(replay, first_replay)
                    else:
                        self.assertEqual(actual[-1].argmax().item(), first_logits[-1].argmax().item())

    def test_q5_logits_and_generation(self):
        case = self.math_case()
        for policy in ("static-b", "static-gpu-layers"):
            with self.subTest(policy=policy), ExitStack() as stack:
                model = self.load(stack, "q6", policy)
                self.check_math(model, case, policy, 2)
            self.assertEqual(self.store.leases, 0)

    def test_dynamic_cache_cold_and_warm_top1(self):
        case = self.math_case()
        model = self.load(self.stack, "q6", "dynamic-cache")
        self.check_math(model, case, "dynamic-cache", 5)

    def test_llama_cpp_frozen_trace(self):
        runs = self.path.parents[2] / "runs"
        cases = (("block", 128, runs / "q3/reference/trace"),
                 ("zh", 33, runs / "q1/audit/trace"))
        if not all(folder.is_dir() for _, _, folder in cases):
            self.skipTest("Requires both local llama.cpp frozen trace directories")
        _, tokenizer = cli.load_metadata(self.path.parent / "hf-metadata")
        frozen, _ = frozen_cases(runs, tokenizer)
        model = self.load(self.stack, "q6", "static-b")
        for name, length, folder in cases:
            with self.subTest(case=name):
                trace = json.loads((folder / "results.jsonl").read_bytes())
                self.assertEqual(trace["case"], name)
                self.assertIs(trace["match"], True)
                ids = trace["gguf_ids"]
                self.assertEqual(len(ids), length)
                self.assertEqual(ids, frozen[name][:length])
                steps = trace["steps"][:2]
                self.assertEqual([step["position"] for step in steps], [length - 1, length])
                tokens = [step["top10"][0][0] for step in steps]
                replay = self.replay(model, ids, tokens)
                for index, step in enumerate(steps):
                    with self.subTest(step=index):
                        ref_ids, values = zip(*step["top10"])
                        self.check_top10(replay[index], list(ref_ids), torch.tensor(values))

    def test_native_rollback_and_recovery(self):
        model = self.load(self.stack, "q6", "dynamic-cache")
        state = model.new_state()
        model.prefill(self.ids, state)
        before = state.clone()
        original = vars(state)
        self.assertEqual(state.seq_len, len(self.ids))
        self.assertGreater(state.gdn[0].recurrent_state.abs().sum().item(), 0)
        self.assertGreater(state.qsa[3].k_cache.abs().sum().item(), 0)
        self.assertTrue(state.ple[1].prev_tokens)
        for method, options in (("forward_chunk", {}), ("prefill", {"prefill_chunk": 1}),
                                ("generate", {"max_new_tokens": 3})):
            with self.subTest(method=method):
                cancel = Event()
                layer = model.bank.gdn_moe_layer

                def interrupt(*args, **kwargs):
                    result = layer(*args, **kwargs)
                    if args[0] == 20:
                        cancel.set()
                    return result

                with patch.object(model.bank, "gdn_moe_layer", interrupt):
                    with self.assertRaises(CancelledError):
                        getattr(model, method)([17, 18], state, cancel=cancel, **options)
                self.assertTrue(cancel.is_set())
                self.assertIs(vars(state), original)
                check_state(self, state, before)

        emitted = []

        def fail(token):
            emitted.append(token)
            if len(emitted) == 2:
                raise RuntimeError("callback failure")

        with self.assertRaisesRegex(RuntimeError, "callback failure"):
            model.generate([17], state, on_token=fail, forced_tokens=[10, 11, 12])
        self.assertEqual(emitted, [10, 11])
        check_state(self, state, before)
        result = model.generate([17], state, forced_tokens=[10, 11, 12])
        self.assertEqual(result["tokens"], [10, 11, 12])
        self.assertEqual(state.seq_len, before.seq_len + 3)

    def test_native_profile_and_256(self):
        model = self.load(self.stack, "q6", "static-b")
        state = model.new_state()
        ids = (self.ids * 64)[:256]
        self.assertEqual(len(ids), 256)
        events = []
        event_type = torch.cuda.Event

        class ObservedEvent(event_type):
            def record(self, stream=None):
                super().record(stream)
                events.append((self, stream))

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream), patch.object(torch.cuda, "Event", ObservedEvent):
            start = perf_counter()
            logits, profile = model.prefill(ids, state, prefill_chunk=256, profile=True)
            wall_ms = (perf_counter() - start) * 1000
        self.assertEqual(state.seq_len, 256)
        self.assertEqual(logits.shape, (1, 248320))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(len(profile["moe_stats"]), 40)
        self.assertGreater(profile["ple_reads"], 0)
        self.assertGreater(profile["read_bytes"], 0)
        names = ["embed_ms"]
        for i in range(40):
            if i == 1:
                names.append("ple_ms")
            if i % 4 == 3:
                names.extend(["qsa_hc_ms", "qsa_attn_ms", "qsa_post_moe_ms"])
            else:
                names.append("gdn_moe_ms")
        names.append("head_ms")
        self.assertEqual(len(events), 2 * len(names))
        self.assertTrue(all(s == stream and event.query() for event, s in events))
        for name in set(names):
            elapsed = sum(events[2*i][0].elapsed_time(events[2*i+1][0])
                          for i, key in enumerate(names) if key == name)
            self.assertGreater(elapsed, 0)
            self.assertEqual(profile[name], elapsed)
        self.assertGreater(profile["total_ms"], 0)
        self.assertLessEqual(profile["total_ms"], wall_ms)
        self.assertGreater(profile["total_ms"], profile["head_ms"])
