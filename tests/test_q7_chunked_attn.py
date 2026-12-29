"""Q7 online softmax, allocation and admission contracts."""
from contextlib import ExitStack
from dataclasses import replace
import itertools
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from nanovllm.layers.qsa import QSAState
from nanovllm.models.qwen4_q6 import Qwen4Q6Model
from nanovllm.weights.q6_bridge import plan_q6_memory
from tests import test_q7_budget_ref as budget
from tests import test_q7_qsa as base
from tests.test_q7_engine import MODEL, cli, q6tests, q7


@unittest.skipUnless(MODEL and os.name == "nt" and torch.cuda.is_available(), "Windows CUDA weights")
class NativeTests(unittest.TestCase):
    def test_long_slots(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        path = Path(MODEL).resolve()
        spec, tok = cli.load_metadata(path.parent / "hf-metadata")
        frozen, refs = q6tests.frozen_cases(path.parents[2] / "runs", tok)
        dll = os.getenv("Q4_RUNTIME_DIR", str(path.parents[2] / "runtime/b13735/win"))
        construct = Qwen4Q6Model.from_resident

        def checked_load(*args, **kwargs):
            self.assertIs(kwargs["chunked_attn"], True)
            for bad in (0, 1, "false", None):
                with self.assertRaisesRegex(ValueError, "boolean QSA options"):
                    construct(*args, **dict(kwargs, chunked_attn=bad))
            return construct(*args, **kwargs)

        for length in (16384, 32768):
            args = cli.build_parser().parse_args([
                "--engine-mode", "q6", "--model", MODEL, "--dll-dir", dll,
                "--max-len", str(length), "--ids", "1"])
            cli.validate_args(args)
            with self.subTest(length=length), q7.WeightStore(path, rehash=False) as store:
                q7.q6.verify_release(q7.q6.release(store, []))
                with ExitStack() as stack:
                    with patch.object(Qwen4Q6Model, "from_resident", checked_load):
                        model, cpu, gpu = cli.load_model(stack, store, spec, args, max_len=length)
                    self.assertIs(model.chunked_attn, True)
                    self.exercise(model, tok, length, frozen["math"], refs["math"])
                self.assertEqual(store.leases, 0)
                self.assertEqual(torch.cuda.memory_allocated(), 0)
                q7.q6.verify_release(q7.q6.release(store, [cpu, gpu]))

    def exercise(self, model, tok, length, ids, ref):
        state = model.new_state()
        cli.check_capacity(model, state, length)
        self.assertEqual(len(state.qsa), 10)
        for slot in state.qsa.values():
            self.assertEqual(slot.k_cache.shape, (length, 2, 256))
            self.assertEqual(slot.v_cache.shape, (length, 2, 256))
        seen = set()

        def observe(i, forward):
            def run(*args, **kwargs):
                self.assertIs(kwargs["chunked_attn"], True)
                seen.add(i)
                return forward(*args, **kwargs)
            return run

        with ExitStack() as stack:
            for i, layer in model.qsa.items():
                stack.enter_context(patch.object(layer, "forward", observe(i, layer.forward)))
            output = model.generate(ids, state, max_new_tokens=4, stop_token_ids=tok.eos_token_ids)
            self.assertEqual(seen, set(model.qsa))
        self.assertEqual(output["tokens"], ref["tokens"])
        self.assertEqual(output["stop_reason"], "eos")
        self.assertEqual(tok.decode(output["tokens"], skip_special_tokens=True), "323")


def reference(q, state, visible, *, fp32_scores=False):
    cfg = state.cfg
    n = visible.size(1)
    heads = torch.arange(cfg.num_heads, device=q.device) // (cfg.num_heads // cfg.num_kv_heads)
    k = state.k_cache[:n][:, heads]
    v = state.v_cache[:n].double()[:, heads]
    if fp32_scores:
        # At extreme scales, isolate softmax from rounding in the FP32 dot and scale.
        dots = torch.einsum("thd,shd->ths", q.float(), k.float())
        scores = (dots * (1 / math.sqrt(cfg.head_dim))).double()
    else:
        scores = torch.einsum("thd,shd->ths", q.double(), k.double()) / math.sqrt(cfg.head_dim)
    probs = scores.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
    return torch.einsum("ths,shd->thd", probs, v).float()


class ChunkTests(unittest.TestCase):
    fixture = base.Q7Tests.fixture
    live = base.Q7Tests.live
    setUp = base.Q7Tests.setUp

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def close(self, x, y):
        self.assertTrue(torch.isfinite(x).all())
        self.assertTrue(torch.isfinite(y).all())
        self.assertLess((x - y).abs().max().item(), 1e-5)

    def test_chunks(self):
        for device, dtype, ratio in itertools.product(base.DEVICES, (torch.float16, torch.float32), (4, 3)):
            top = 2048 if ratio == 4 else 2046
            model, x = self.fixture(4352, device, dtype, compress_ratio=ratio,
                                    compact_index_raw=True, indexer_top_k=top)
            a, b = [QSAState.zeros(model.cfg, device) for _ in range(2)]
            for end in [19, 147, *range(403, 2040, 256), 2040, top-1, top, top+1,
                        top+129, *range(top+385, 4096, 256), 4096, 4352]:
                start = a.seq_len
                with self.subTest(device=device, dtype=dtype, ratio=ratio, start=start, end=end):
                    chunk = x[start:end]
                    with patch.object(model, "_chunked_attention", wraps=model._chunked_attention) as online, \
                            patch.object(model, "_decode_indices", wraps=model._decode_indices) as sparse:
                        actual = model(chunk, a, fast_path=False, chunked_attn=True)
                        self.assertEqual(online.call_count, int(len(chunk) > 1))
                        self.assertEqual(sparse.call_count, int(len(chunk) == 1 and end > top))
                    dense = model(chunk, b.clone(), fast_path=False, chunked_attn=False)
                    traced, trace = model(chunk, b, return_intermediates=True)
                    self.live(a, b)
                    self.close(actual, dense)
                    self.close(actual, traced)
                    pos = torch.arange(start, end, device=device)[:, None]
                    cells = torch.arange(end, device=device)
                    # Independently rank all completed pools, using token order for ties.
                    scores = (trace["indexer_q"] @ trace["indexer_k"].T).relu().sum(1)
                    groups = torch.arange(scores.size(1), device=device)
                    scores.masked_fill_((groups + 1) * ratio > pos + 1, -torch.inf)
                    rank = scores.argsort(descending=True, stable=True).argsort()
                    ranks = torch.nn.functional.pad(rank, (0, 1), value=top)
                    visible = (cells <= pos) & ((cells // ratio == (pos + 1) // ratio)
                                                | (ranks[:, cells // ratio] < top // ratio))
                    self.assertTrue(torch.equal(visible, trace["indexer_sel"].isfinite()))
                    attended = reference(trace["q_qsa"], b, visible)
                    gate = model.proj_q(chunk).view(len(chunk), 4, 2, 8)[:, :, 1]
                    expected = model.proj_o((attended * gate.sigmoid()).flatten(1))
                    self.close(actual, expected)
                    self.close(dense, expected)

    def test_scaled_forward(self):
        for device, dtype in itertools.product(base.DEVICES, (torch.float16, torch.float32)):
            model, x = self.fixture(640, device, dtype)
            state = QSAState.zeros(model.cfg, device)
            for part in x[:512].split(128):
                model(part, state)
            chunk = x[512:]
            gate = model.proj_q(chunk).view(128, 4, 2, 8)[:, :, 1]
            visible = torch.arange(640, device=device) <= torch.arange(512, 640, device=device)[:, None]
            for scale in (1e-8, 1e4, -1e4):
                scaled = replace(model, attn_q_norm=model.attn_q_norm * scale)
                other = state.clone()
                dense, trace = scaled(chunk, other, chunked_attn=False, return_intermediates=True)
                actual = scaled(chunk, state.clone(), chunked_attn=True)
                expected = reference(trace["q_qsa"], other, visible, fp32_scores=abs(scale) == 1e4)
                ref = model.proj_o((expected * gate.sigmoid()).flatten(1))
                with self.subTest(device=device, dtype=dtype, scale=scale):
                    self.close(actual, dense)
                    self.close(actual, ref)
                    self.close(dense, ref)

    def test_large_valid_group(self):
        model, x = self.fixture(1025, compress_ratio=1024, indexer_top_k=2048)
        a, b = [QSAState.zeros(model.cfg, "cpu") for _ in range(2)]
        for part in x.split(128):
            dense = model(part, b, chunked_attn=False)
            self.close(model(part, a, chunked_attn=True), dense)
            self.live(a, b)

    def test_cross_top_k(self):
        for device, dtype, size in itertools.product(base.DEVICES, (torch.float16, torch.float32),
                                                      (128, 256)):
            model, x = self.fixture(2040 + size, device, dtype, compact_index_raw=True)
            state = QSAState.zeros(model.cfg, device)
            for part in x[:2040].split(128):
                model(part, state, fast_path=True)
            other = state.clone()
            chunk = x[2040:]
            dense, trace = model(chunk, other, chunked_attn=False, return_intermediates=True)
            actual = model(chunk, state, fast_path=True, chunked_attn=True)
            self.live(state, other)
            self.close(actual, dense)
            pos = torch.arange(2040, len(x), device=device)[:, None]
            cells = torch.arange(len(x), device=device)
            groups = trace["indexer_top_k"]
            selected = torch.zeros(len(chunk), len(x) // 4, dtype=torch.bool, device=device)
            selected.scatter_(1, groups, True)
            visible = (cells <= pos) & (selected[:, cells // 4] | (cells // 4 == (pos + 1) // 4))
            expected = reference(trace["q_qsa"], other, visible)
            gate = model.proj_q(chunk).view(size, 4, 2, 8)[:, :, 1]
            self.close(actual, model.proj_o((expected * gate.sigmoid()).flatten(1)))

    def test_retry(self):
        for device, compact, failure in itertools.product(
                base.DEVICES, (True, False), ("_chunked_attention", "proj_o")):
            model, x = self.fixture(600, device, compact_index_raw=compact)
            state = QSAState.zeros(model.cfg, device)
            for part in x[:519].split(128):
                model(part, state, chunked_attn=True)
            saved = state.clone()
            with patch.object(model, failure, side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    model(-x[519:], state, chunked_attn=True)
            self.live(state, saved)
            base.bits(model(x[519:], state, chunked_attn=True),
                      model(x[519:], saved, chunked_attn=True))
            self.live(state, saved)

    def test_empty_blocks_and_extremes(self):
        for device, dtype, heads in itertools.product(
                base.DEVICES, (torch.float16, torch.float32), (2, 6, 16)):
            model, _ = self.fixture(2048, device, dtype, indexer_top_k=8)
            model = replace(model, cfg=replace(model.cfg, num_heads=heads))
            state = QSAState.zeros(model.cfg, device)
            state.v_cache.copy_(torch.randn(state.v_cache.shape, generator=self.gen))
            state.k_cache.zero_()
            state.k_cache[1024:1028, :, 0] = 1
            pos = torch.tensor([2039, 2043, 2047], device=device)
            picked = torch.zeros(3, 512, dtype=torch.bool, device=device)
            picked[0, [0, 256]] = True
            picked[1, [256, 257]] = True
            picked[2, [128, 129]] = True
            q = torch.zeros(heads, 3, 8, device=device).transpose(0, 1)
            for scale in (0, 1e5, -1e5, 1e-8):
                q[:, :, 0] = scale
                actual = model._chunked_attention(q, state, picked, pos, 2048)
                self.close(actual, reference(q, state, picked.repeat_interleave(4, 1)))
            _, _, ties = model._pick(q[:, :2] * 0, q.new_zeros(512, 8), pos)
            self.assertTrue(ties[:, :2].all())
            self.assertFalse(ties[:, 2:].any())
            with self.assertRaisesRegex(RuntimeError, "denominator"):
                model._chunked_attention(q, state, picked.zero_(), pos, 2048)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_allocator(self):
        cfg = base.QSAConfig(hidden_size=16, max_seq_len=32768, compact_index_raw=True)

        def linear(out, width=16):
            weight = (torch.randn(out, width, generator=self.gen) / math.sqrt(width)).cuda()
            return lambda x: torch.nn.functional.linear(x, weight)

        model = base.Qwen4QSA(cfg, linear(8192), linear(512), linear(512), linear(16, 4096),
                              linear(512), linear(128),
                              *[torch.ones(n, device="cuda") for n in (256, 256, 128, 128)])
        state = QSAState.zeros(cfg, "cuda:0")
        x = torch.randn(32768, 16, generator=self.gen).cuda()
        torch.cuda.empty_cache()
        samples = []
        for part in x.split(128):
            self.assertTrue(model(part, state, chunked_attn=True).isfinite().all())
            samples.append(torch.cuda.memory_reserved())
        self.assertEqual(state.seq_len, 32768)
        print("reserved bytes 8K/16K/32K", [samples[i-1] for i in (64, 128, 256)], flush=True)
        # Allow index scores, sort scratch and allocator rounding after 8K warm-up.
        self.assertLessEqual(max(samples[63:]) - min(samples[63:]), 128 * budget.M)


class AdmissionTests(unittest.TestCase):
    def test_budget(self):
        store = budget.BudgetTests.store
        for bad in (0, 1, None, "false"):
            with self.assertRaisesRegex(ValueError, "chunked_attn"):
                plan_q6_memory(store, None, budget.MEM, chunked_attn=bad)
        for n, size in itertools.product((16384, 32768), (128, 256)):
            opts = dict(length=n, max_length=32768, prefill_chunk=size, compact_state=True)
            default = plan_q6_memory(store, None, budget.MEM, **opts)
            totals = {}
            for enabled in (True, False):
                args = dict(opts, chunked_attn=enabled)
                plan = plan_q6_memory(store, None, budget.MEM, **args)
                if enabled:
                    self.assertEqual(plan, default)
                need = totals[enabled] = plan["total_vram_need"]
                self.assertEqual(plan_q6_memory(store, None, dict(budget.MEM, free=need),
                                                **args)["remaining"], 0)
                with self.assertRaisesRegex(MemoryError, f"CUDA: need {need}, available {need-1}"):
                    plan_q6_memory(store, None, dict(budget.MEM, free=need-1), **args)
            dense = n * (4096 + 128 * size)
            self.assertEqual(default["breakdown"]["workspace"], 192 * budget.M)
            self.assertEqual(totals[False] - totals[True], dense - 192 * budget.M)
            full = plan_q6_memory(store, None, budget.MEM, **dict(opts, compact_state=False))
            self.assertEqual(full["breakdown"]["workspace"], dense)
