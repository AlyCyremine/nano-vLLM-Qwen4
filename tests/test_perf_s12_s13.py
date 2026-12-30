"""S1.2/S1.3 QSA, model transactions and benchmark contracts without model weights."""
from collections import Counter
from concurrent.futures import CancelledError
from contextlib import ExitStack, nullcontext, redirect_stderr
from dataclasses import replace
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, create_autospec, patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nanovllm.layers.qsa import QSAState
from nanovllm.models import qwen4_q6 as engine
from scripts import qwen4_perf_s12_s13 as perf
from tests import test_perf_s14 as s14
from tests import test_q7_qsa as qsa
from tests.test_q7_engine import Alphabet
import qwen4_q7 as q7


FLAGS = ("pooled_view", "fixed_sparse_decode", "chunked_skip_empty")
INVALID = (0, 1, None, "true")
BOOL = (False, True)


class Operators(TorchDispatchMode):
    """Observe real tensor operations, including implicit host scalar reads."""
    def __init__(self, pool=None):
        super().__init__()
        self.counts = Counter()
        self.pool = pool.untyped_storage().data_ptr() if pool is not None else None
        self.pool_cats = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name
        self.counts[name] += 1
        if name == "aten::cat" and self.pool is not None:
            self.pool_cats += any(t.untyped_storage().data_ptr() == self.pool for t in args[0])
        if name == "aten::index" and any(
                t is not None and t.dtype == torch.bool for t in args[1]):
            self.counts["bool_index"] += 1
        return func(*args, **(kwargs or {}))


class TensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)


class AttentionTests(TensorTests):
    fixture = qsa.Q7Tests.fixture
    setUp = qsa.Q7Tests.setUp
    live = qsa.Q7Tests.live

    def identical(self, a, b):
        self.assertEqual(a.seq_len, b.seq_len)
        self.assertIs(a._index_valid, b._index_valid)
        for name in ("k_cache", "v_cache", "indexer_k_raw", "indexer_k_pooled"):
            s14.exact(getattr(a, name), getattr(b, name))

    def test_strict_flags_before_writes(self):
        layer, x = self.fixture()
        state = QSAState.zeros(layer.cfg, "cpu")
        before = state.clone()
        for name, value in product(FLAGS, INVALID):
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, "bool"):
                    layer(x[:4], state, **{name: value})
                self.identical(state, before)
        for value in INVALID:
            with self.assertRaisesRegex(ValueError, "bool"):
                layer._chunked_attention(None, state, None, None, 4, chunked_skip_empty=value)

    def test_pooled_view_bitwise_at_both_boundaries(self):
        for device, compact, dtype in product(qsa.DEVICES, BOOL, (torch.float16, torch.float32)):
            layer, x = self.fixture(4104, device, dtype, compact_index_raw=compact)
            state = QSAState.zeros(layer.cfg, device)
            for boundary in (2048, 4096):
                start = boundary - 2
                for chunk in x[state.seq_len:start].split(256):
                    layer(chunk, state, fast_path=True, chunked_attn=True, pooled_view=False)
                ref = state.clone()
                for end in range(start + 1, boundary + 5):
                    with self.subTest(device=device, compact=compact, dtype=dtype, end=end):
                        row = x[end-1:end]
                        actual = layer(row, state, pooled_view=True)
                        expected = layer(row, ref, pooled_view=False)
                        s14.exact(actual, expected)
                        self.identical(state, ref)
                        self.assertEqual(state.seq_len, end)
                        if end == 2047:
                            a, b = state.clone(), ref.clone()
                            s14.exact(layer(x[end:end+1], a, fast_path=True, pooled_view=True),
                                      layer(x[end:end+1], b, fast_path=True, pooled_view=False))
                            self.identical(a, b)
                        if end <= boundary + 2:
                            for chunked in BOOL:
                                a, b = state.clone(), ref.clone()
                                part = x[end:end+5]
                                s14.exact(layer(part, a, chunked_attn=chunked, pooled_view=True),
                                          layer(part, b, chunked_attn=chunked, pooled_view=False))
                                self.identical(a, b)

    def test_pool_storage_and_no_join_on_dense_sparse_and_chunked_paths(self):
        for compact, view, (n, count, options) in product(BOOL, BOOL, (
                (7, 1, {}), (11, 1, {}), (12, 1, {}), (9, 7, dict(chunked_attn=True)))):
            with self.subTest(compact=compact, view=view, n=n, count=count):
                layer, x = self.fixture(indexer_top_k=8, compact_index_raw=compact)
                state = QSAState.zeros(layer.cfg, "cpu")
                layer(x[:n], state)
                pool = state.indexer_k_pooled
                with Operators(pool) as ops, patch.object(layer, "_rank", wraps=layer._rank) as rank:
                    layer(x[n:n+count], state, pooled_view=view, **options)
                rank.assert_called_once()
                pooled = rank.call_args.args[1]
                self.assertEqual(len(pooled), (n + count) // 4)
                self.assertEqual(pooled.data_ptr() == pool.data_ptr(), view)
                self.assertEqual(ops.pool_cats, int(not view))

    def test_trace_survives_reset_and_overwrite(self):
        for compact, view in product(BOOL, BOOL):
            layer, x = self.fixture(compact_index_raw=compact, indexer_top_k=8)
            state = QSAState.zeros(layer.cfg, "cpu")
            layer(x[:7], state)
            _, trace = layer(x[7:17], state, pooled_view=view, return_intermediates=True)
            saved = state.indexer_k_pooled[:4].clone()
            s14.exact(trace["indexer_k"], saved)
            self.assertNotEqual(trace["indexer_k"].untyped_storage().data_ptr(),
                                state.indexer_k_pooled.untyped_storage().data_ptr())
            state.reset()
            layer(-x[:17], state)
            self.assertFalse(torch.equal(saved, state.indexer_k_pooled[:4]))
            s14.exact(trace["indexer_k"], saved)

    def test_forward_failure_clears_only_uncommitted_pools_and_retries(self):
        cases = (("_chunked_attention", 9, dict(chunked_attn=True)),
                 ("proj_o", 9, dict(chunked_attn=True)),
                 ("proj_o", 1, {}), ("proj_o", 9, dict(return_intermediates=True)))
        for device, compact, (site, size, options) in product(qsa.DEVICES, BOOL, cases):
            with self.subTest(device=device, compact=compact, site=site, size=size, options=options):
                layer, x = self.fixture(device=device, indexer_top_k=8, compact_index_raw=compact)
                state = QSAState.zeros(layer.cfg, device)
                n, end = 11, 11 + size
                layer(x[:n], state)
                pool = state.indexer_k_pooled
                first, count = n // 4, end // 4
                pool[count:].fill_(71)
                before = state.clone()
                pool[first:count].fill_(float("nan"))
                original = getattr(layer, site)

                def interrupt(*args, **kwargs):
                    original(*args, **kwargs)
                    self.assertEqual(state.seq_len, n)
                    suffix = pool[first:count]
                    if options.get("return_intermediates"):
                        self.assertTrue(suffix.isnan().all())
                    else:
                        self.assertTrue(suffix.isfinite().all() and suffix.abs().sum() > 0)
                    raise RuntimeError("after write")

                with patch.object(layer, site, interrupt), self.assertRaisesRegex(RuntimeError, "after write"):
                    layer(-x[n:end], state, pooled_view=True, **options)
                self.live(state, before)
                s14.exact(pool, before.indexer_k_pooled)
                s14.exact(layer(x[n:end], state), layer(x[n:end], before, pooled_view=False))
                self.identical(state, before)

    def test_restore_commit_bounds_tail_and_validity(self):
        for compact, rem, append in product(BOOL, range(4), (0, 1, 9)):
            with self.subTest(compact=compact, remainder=rem, append=append):
                layer, x = self.fixture(compact_index_raw=compact, indexer_top_k=8)
                state = QSAState.zeros(layer.cfg, "cpu")
                n = 8 + rem
                layer(x[:n], state)
                before, snap = state.clone(), state.snapshot_commit()
                if append:
                    layer(x[n:n+append], state)
                state._index_valid = False
                state._raw_tail(n).fill_(37)
                pool = state.indexer_k_pooled
                stop = (n + append) // 4
                pool[n//4:stop].fill_(float("nan"))
                pool[stop:].fill_(73)
                state.restore_commit(snap)
                self.live(state, before)
                s14.exact(pool[n//4:stop], torch.zeros_like(pool[n//4:stop]))
                s14.exact(pool[stop:], torch.full_like(pool[stop:], 73))

    def test_fixed_indices_exact_stable_order_and_no_host_read(self):
        ends = (*range(2049, 2056), *range(4095, 4101))
        for device, ratio in product(qsa.DEVICES, (4, 3)):
            top = 2048 // ratio * ratio
            layer, _ = self.fixture(4100, device, compress_ratio=ratio, indexer_top_k=top)
            for end, ties in product(ends, BOOL):
                with self.subTest(device=device, ratio=ratio, end=end, ties=ties):
                    groups = end // ratio
                    pos = torch.tensor([end - 1], device=device)
                    query = torch.randn(1, 2, 8, generator=self.gen).to(device)
                    pooled = torch.randn(groups, 8, generator=self.gen).to(device)
                    if ties:
                        # Every seventh block ties, including at the selection cutoff.
                        query.zero_()[:, :, 0] = 1
                        pooled.zero_()[:, 0] = torch.arange(groups, device=device) % 7
                    with Operators() as generic:
                        old = layer._decode_indices(query, pooled, pos, end)
                    self.assertGreater(generic.counts["aten::gather"], 0)
                    self.assertGreater(generic.counts["bool_index"], 0)
                    with Operators() as fixed:
                        new = layer._decode_indices(query, pooled, pos, end, fixed=True)
                    for op in ("aten::gather", "aten::isfinite", "bool_index", "aten::nonzero",
                               "aten::masked_select", "aten::all", "aten::any", "aten::item",
                               "aten::_local_scalar_dense"):
                        self.assertEqual(fixed.counts[op], 0, op)
                    s14.exact(new, old)
                    self.assertEqual(len(new), top + end % ratio)
                    self.assertTrue((new[1:] > new[:-1]).all())
                    if ties:
                        blocks = sorted(range(groups), key=lambda b: -(b % 7))[:top // ratio]
                        tokens = [b * ratio + i for b in sorted(blocks) for i in range(ratio)]
                        self.assertEqual(new.tolist(), tokens + list(range(groups * ratio, end)))

    @unittest.skipUnless(torch.cuda.is_available(), "Requires synthetic CUDA tensors")
    def test_fixed_decode_cuda_sync_guard(self):
        layer, _ = self.fixture(4100, "cuda:0")
        q = torch.ones(1, 2, 8, device="cuda:0")
        for end in range(4095, 4099):
            pools = torch.randn(end // 4, 8, generator=self.gen).to("cuda:0")
            pos = torch.tensor([end - 1], device="cuda:0")
            expected = layer._decode_indices(q, pools, pos, end)
            prior = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                actual = layer._decode_indices(q, pools, pos, end, fixed=True)
            finally:
                torch.cuda.set_sync_debug_mode(prior)
            s14.exact(actual, expected)

    def test_general_decode_for_short_multirow_incomplete_and_future_pools(self):
        layer, _ = self.fixture(indexer_top_k=8)
        for end, rows, groups, fixed in ((8, 1, 2, True), (16, 2, 4, True),
                                         (16, 1, 1, True), (16, 1, 5, True), (16, 1, 4, False)):
            with self.subTest(end=end, rows=rows, groups=groups, fixed=fixed):
                q = torch.ones(rows, 2, 8)
                pools = torch.arange(groups, dtype=torch.float32)[:, None].expand(groups, 8)
                pos = torch.arange(end - rows, end)
                expected = layer._decode_indices(q, pools, pos, end)
                with Operators() as ops:
                    actual = layer._decode_indices(q, pools, pos, end, fixed=fixed)
                self.assertGreater(ops.counts["aten::gather"], 0)
                s14.exact(actual, expected)
                self.assertTrue((actual < end).all())

    def test_decode_forward_routes_fixed_flag(self):
        layer, x = self.fixture(indexer_top_k=8)
        state = QSAState.zeros(layer.cfg, "cpu")
        layer(x[:15], state)
        ref = state.clone()
        with self.assertRaisesRegex(ValueError, "positions"):
            layer(x[15:16], state, positions=[3], fixed_sparse_decode=True)
        self.identical(state, ref)
        with Operators() as fast:
            out = layer(x[15:16], state, fixed_sparse_decode=True)
        with Operators() as slow:
            other = layer(x[15:16], ref, fixed_sparse_decode=False)
        self.assertEqual(fast.counts["bool_index"], 0)
        self.assertGreater(slow.counts["bool_index"], 0)
        s14.exact(out, other)
        self.identical(state, ref)

    def test_empty_blocks_counters_reductions_and_fp64_reference(self):
        # Only blocks 1 and 3 visible. Each row has different empty spans.
        end = 5 * 512
        for device, dtype in product(qsa.DEVICES, (torch.float16, torch.float32)):
            layer, _ = self.fixture(end + 4, device, dtype, indexer_top_k=12)
            self.assertIsNone(layer._chunk_stats)
            state = QSAState.zeros(layer.cfg, device)
            state.k_cache[1536:1540, :, 0] = 1
            state.v_cache.copy_(torch.randn(state.v_cache.shape, generator=self.gen))
            state.k_cache[end:].fill_(float("nan"))
            state.v_cache[end:].fill_(float("nan"))
            pos = torch.tensor([end - 9, end - 5, end - 1], device=device)
            picked = torch.zeros(3, end // 4, dtype=torch.bool, device=device)
            picked[0, [128, 129, 384]] = True
            picked[1, 128] = picked[2, 384] = True
            visible = picked.repeat_interleave(4, dim=1)
            k = state.k_cache[:end].double().repeat_interleave(2, dim=1)
            v = state.v_cache[:end].double().repeat_interleave(2, dim=1)
            q = torch.zeros(4, 3, 8, device=device).transpose(0, 1)
            for scale in (0, 1e-8, 1e4, -1e4):
                q[:, :, 0] = scale
                scores = torch.einsum("thd,shd->ths", q.double(), k) / math.sqrt(8)
                probs = scores.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
                ref = torch.einsum("ths,shd->thd", probs, v)
                with Operators() as default:
                    base = layer._chunked_attention(q, state, picked, pos, end)
                self.assertEqual(default.counts["aten::any"], 5)
                self.assertEqual(default.counts["aten::bmm"], 2)
                self.assertLess((base - ref).abs().max().item(), 1e-5)
                for skip, collect in product(BOOL, BOOL):
                    stats = [0, 0] if collect else None
                    with self.subTest(device=device, dtype=dtype, scale=scale, skip=skip, stats=collect):
                        with patch.object(layer, "_chunk_stats", stats), Operators() as ops:
                            result = layer._chunked_attention(q, state, picked, pos, end,
                                                              chunked_skip_empty=skip)
                        self.assertEqual(ops.counts["aten::any"], 5 if skip or collect else 0)
                        self.assertEqual(ops.counts["aten::bmm"], 2 if skip else 5)
                        if collect:
                            self.assertEqual(stats, [5, 3])
                        self.assertLess((result - base).abs().max().item(), 1e-5)
                        self.assertLess((result - ref).abs().max().item(), 1e-5)
            for skip, collect in product(BOOL, BOOL):
                stats = [0, 0] if collect else None
                with patch.object(layer, "_chunk_stats", stats), self.assertRaisesRegex(
                        RuntimeError, "denominator"):
                    layer._chunked_attention(q, state, picked.zero_(), pos, end, chunked_skip_empty=skip)
                if collect:
                    self.assertEqual(stats, [5, 5])

    def test_chunked_forward_uses_default_skip_and_no_stats_on_timed_path(self):
        layer, x = self.fixture(indexer_top_k=8)
        state = QSAState.zeros(layer.cfg, "cpu")
        with Operators() as default:
            out = layer(x, state, chunked_attn=True)
        with Operators() as no_skip:
            ref = layer(x, QSAState.zeros(layer.cfg, "cpu"), chunked_attn=True, chunked_skip_empty=False)
        self.assertEqual(default.counts["aten::any"], 1)
        self.assertEqual(no_skip.counts["aten::any"], 0)
        self.assertIsNone(layer._chunk_stats)
        s14.exact(out, ref)


class ModelTests(TensorTests):
    state_equal = s14.StateChecks.state_equal

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.multiple(engine, _GDN=(0, 1, 2), _QSA=(3, 7)))
        self.model = stack.enter_context(s14.small_model())

    def test_resident_and_setter_validation_and_defaults(self):
        m = self.model
        m.bank.store = m._store
        resident = Mock(spec=engine.Q6Resident, bank=m.bank)
        cpu = Mock(spec=engine.Q6Backend, gpu=False)
        args = (m._store, resident, cpu, engine._TOPOLOGY)
        for name, bad in product(FLAGS, INVALID):
            with self.subTest(name=name, bad=bad):
                with self.assertRaisesRegex(TypeError, name):
                    setattr(m, name, bad)
                self.assertIs(getattr(m, name), True)
                with self.assertRaisesRegex(ValueError, "bool"):
                    engine.Qwen4Q6Model.from_resident(*args, **{name: bad})
        resident.live.assert_not_called()
        # Replace only the native weight loaders, keeping the real option handling.
        with patch.object(engine.Qwen4PLE, "from_resident", return_value=m.ple), \
                patch.object(engine.Qwen4QSA, "from_resident", side_effect=lambda *a, **kw: m.qsa[kw["layer"]]), \
                patch.object(engine, "Q6ExpertLayer", return_value=nullcontext(SimpleNamespace(slots=0))):
            for opts in ({}, dict.fromkeys(FLAGS, False), dict(fixed_sparse_decode=False)):
                with engine.Qwen4Q6Model.from_resident(*args, max_seq_len=32, **opts) as loaded:
                    for name in FLAGS:
                        self.assertIs(getattr(loaded, name), opts.get(name, True))

    def test_fast_and_regular_forward_all_flags(self):
        m = self.model
        self.assertTrue(engine._can_dispatch(m.bank))
        for fast, values in product(BOOL, product(BOOL, repeat=3)):
            with self.subTest(fast=fast, values=values):
                m.fast_dispatch = fast
                for name, value in zip(FLAGS, values):
                    setattr(m, name, value)
                with patch.object(m, "_fast_layers", wraps=m._fast_layers) as dispatch, \
                        patch.object(m.qsa[3], "forward", wraps=m.qsa[3].forward) as forward:
                    m.forward_chunk([3, 2, 1], m.new_state())
                self.assertEqual(dispatch.call_count, int(fast))
                forward.assert_called_once()
                for name, value in zip(FLAGS, values):
                    self.assertIs(forward.call_args.kwargs[name], value)

    def test_legacy_qsa_signature_custom_and_autospec(self):
        m = self.model
        real = m.qsa[3]

        def legacy(x, state, *, positions=None, return_intermediates=False,
                   fast_path=False, sparse_decode=True, chunked_attn=False):
            return real.forward(x, state, positions=positions, return_intermediates=return_intermediates,
                                fast_path=fast_path, sparse_decode=sparse_decode, chunked_attn=chunked_attn)

        for fast, wrapped in product(BOOL, BOOL):
            with self.subTest(fast=fast, wrapped=wrapped):
                m.fast_dispatch = fast
                ids = list(range(11))
                a, b = m.new_state(), m.new_state()
                expected = m.forward_chunk(ids, a)
                forward = create_autospec(legacy, side_effect=legacy) if wrapped else legacy
                with patch.dict(m.qsa, {3: SimpleNamespace(cfg=real.cfg, forward=forward)}):
                    actual = m.forward_chunk(ids, b)
                s14.exact(actual, expected)
                self.state_equal(b, a)

    def test_transaction_rollback_after_early_pool_write_cancel_and_retry(self):
        m = self.model
        for fast, compact in product(BOOL, BOOL):
            with self.subTest(fast=fast, compact=compact):
                m.fast_dispatch = fast
                for i, layer in m.qsa.items():
                    m.qsa[i] = replace(layer, cfg=replace(layer.cfg, compact_index_raw=compact))
                state = m.new_state()
                m.prefill([1] * 7, state)
                before, version = state.clone(), state._version
                ids = [5, 4, 3, 2, 1]

                def fail(_):
                    self.assertEqual(state.qsa[3].seq_len, 12)
                    self.assertEqual(state.qsa[7].seq_len, 7)
                    self.assertTrue(state.qsa[7].indexer_k_pooled[1:3].abs().sum() > 0)
                    raise TypeError("projection fault")

                with patch.object(m.qsa[7], "proj_o", side_effect=fail) as projection, \
                        self.assertRaisesRegex(TypeError, "projection fault"):
                    m.prefill(ids, state)
                projection.assert_called_once()
                self.state_equal(state, before)
                self.assertEqual(state._version, version)
                event = Event()
                options = dict(forced_tokens=[1, 4, 7], prefill_chunk=3)
                with self.assertRaises(CancelledError):
                    m.generate(ids, state, on_token=lambda _: event.set(), cancel=event, **options)
                self.assertTrue(event.is_set())
                self.state_equal(state, before)
                self.assertEqual(state._version, version)
                retry = m.generate(ids, state, **options)
                ref = m.generate(ids, before, **options)
                self.assertEqual(retry["forced_trace"], ref["forced_trace"])
                self.state_equal(state, before)

    def test_empty_blocks_counts_real_prefill_and_restores_bindings(self):
        m = self.model
        prior = m.qsa[3]._chunk_stats = [9, 2]
        for skip in BOOL:
            m.chunked_skip_empty = skip
            counts = perf.empty_blocks(m, m.new_state(), [1] * 18, 4)
            # Two fast chunks through top_k, then three indexed chunks per layer.
            self.assertEqual(counts["layers"], {i: dict(total_blocks=3, empty_blocks=0,
                                                       empty_ratio=0.) for i in (3, 7)})
            self.assertEqual(counts["overall"], dict(total_blocks=6, empty_blocks=0, empty_ratio=0.))
            self.assertIs(m.qsa[3]._chunk_stats, prior)
            self.assertIsNone(m.qsa[7]._chunk_stats)
        with patch.object(m.qsa[7], "proj_o", side_effect=RuntimeError("prefill failed")), \
                self.assertRaisesRegex(RuntimeError, "prefill failed"):
            perf.empty_blocks(m, m.new_state(), [1] * 12, 12)
        self.assertIs(m.qsa[3]._chunk_stats, prior)
        self.assertEqual(prior, [9, 2])
        self.assertIsNone(m.qsa[7]._chunk_stats)
        self.assertIsNone(perf.block_counts(0, 0)["empty_ratio"])

    def test_trial_real_generate_clock_excludes_interstep_work(self):
        m = self.model
        state = m.new_state()
        m.prefill([3], state)
        args = SimpleNamespace(max_new_tokens=3, prefill_chunk=4)
        cuda = Mock()
        cuda.max_memory_allocated.return_value = 20
        cuda.max_memory_reserved.return_value = 40
        original = engine.perf_counter
        # Trial start, model start, prefill, TTFT, three step starts, two decode ends, trial end.
        ticks = [0, 1, 7, 8, 100, 102, 200, 204, 300, 302]
        with patch.object(perf, "perf_counter_ns", side_effect=[t * 10**6 for t in ticks]), \
                patch.object(m, "generate", wraps=m.generate) as generate:
            row = perf.trial(m, state, [1] * 10, args, cuda, lambda: 80)
        self.assertIs(engine.perf_counter, original)
        self.assertEqual(state.seq_len, 12)
        self.assertIsNone(generate.call_args.kwargs.get("on_token"))
        self.assertIs(generate.call_args.kwargs["ignore_eos"], True)
        for key, expected in dict(total_ms=302, prefill_ms=6, ttft_ms=7, decode_mean_ms=3,
                                  decode_median_ms=3, decode_tok_s=1000/3).items():
            self.assertAlmostEqual(row[key], expected)
        for step, expected in zip(row["decode_step_ms"], (2, 4), strict=True):
            self.assertAlmostEqual(step, expected)
        self.assertEqual(cuda.synchronize.call_count, 2)
        cuda.reset_peak_memory_stats.assert_called_once_with()
        self.assertEqual(row["memory_bytes"], dict(nvml_start=80, nvml_end=80, nvml_interval_ms=50,
                                                   nvml_sampled_peak=80, torch_peak_allocated=20,
                                                   torch_peak_reserved=40))


class BenchmarkTests(TensorTests):
    def args(self, mode="ab", *options):
        return perf.build_parser().parse_args([
            "--mode", mode, "--length", "32768", "--out", "unused-report", "--model", "unused-model",
            "--dll-dir", "unused-runtime", "--max-new-tokens", "3", *options])

    def test_cli_rejects_bad_arguments_before_accessing_paths(self):
        for key, values in (("--length", ("0", "2048", "8193", "32769")),
                            ("--warmup", ("-1", "2")), ("--mode", ("other",)),
                            ("--runs", ("1.5",)), ("--max-new-tokens", ("nan",))):
            for value in values:
                with self.subTest(key=key, value=value), redirect_stderr(StringIO()), \
                        self.assertRaises(SystemExit) as err:
                    self.args("ab", key, value)
                self.assertEqual(err.exception.code, 2)
        for mode, key, values in (("ab", "--arms", ("", "bad", "s12,", "s12, s12", "baseline,baseline")),
                                  ("ab", "--runs", ("0", "-1")), ("ab", "--prefill-chunk", ("0", "257")),
                                  ("empty-blocks", "--prefill-chunk", ("1",)),
                                  ("ab", "--max-new-tokens", ("-1", "0", "1", "30720", "32768")),
                                  ("empty-blocks", "--max-new-tokens", ("-1",))):
            for value in values:
                with self.subTest(mode=mode, key=key, value=value), \
                        patch.object(perf.cli, "resolve_paths", side_effect=AssertionError("accepted invalid CLI")), \
                        self.assertRaises(ValueError):
                    perf.main(self.args(mode, key, value))

    def test_existing_output_is_exclusive(self):
        for length, budget in ((8192, 2), (16384, 32), (32768, 30719)):
            args = self.args("ab", "--arms", "s12, baseline", "--length", str(length),
                             "--max-new-tokens", str(budget))
            with patch.object(Path, "mkdir", autospec=True, side_effect=FileExistsError()) as mkdir, \
                    patch.object(Path, "open") as write, self.assertRaises(FileExistsError):
                perf.main(args)
            mkdir.assert_called_once_with(args.out, parents=True, exist_ok=False)
            write.assert_not_called()
            self.assertEqual(args.arms, ["baseline", "s12"])

    def test_trial_rejects_incomplete_generation(self):
        for tokens, steps in (([1, 2], [2., 3.]), ([1, 2, 3], [2.])):
            with self.subTest(tokens=tokens, steps=steps):
                model = Mock()
                model.generate.return_value = dict(tokens=tokens, decode_step_ms=steps,
                                                   prefill_ms=4., first_token_ms=5.)
                with self.assertRaisesRegex(RuntimeError, "Incomplete generation"):
                    perf.trial(model, Mock(), [1], self.args(), Mock(), lambda: 0)

    def test_trial_rejects_invalid_timings_before_metrics_or_json(self):
        for field, bad in (("decode_step_ms", [0., 2.]), ("decode_step_ms", [-1., 2.]),
                           ("decode_step_ms", [float("nan"), 2.]), ("decode_step_ms", [0., 0.]),
                           ("first_token_ms", 0.), ("prefill_ms", float("inf"))):
            with self.subTest(field=field, value=bad):
                result = dict(tokens=[1, 2, 3], decode_step_ms=[1., 2.], prefill_ms=4., first_token_ms=5.)
                result[field] = bad
                model = Mock()
                model.generate.return_value = result
                with patch.object(perf, "perf_counter_ns", side_effect=[0, 30_000_000]), \
                        self.assertRaises((ValueError, RuntimeError)):
                    perf.trial(model, Mock(), [1], self.args(), Mock(), lambda: 0)

    def run_script(self, mode, fault=None):
        args = self.args(mode, "--runs", "2", "--warmup", "1", "--arms", "s12, s12_s13a,s12_s13ab")
        budget = 3 if mode == "ab" else 0
        length = 32768 - budget
        q6 = q7.q6
        store = SimpleNamespace(leases=0)
        bridge = args.dll_dir / s14.STABLE
        cuda = Mock()
        cuda.max_memory_allocated.return_value = 10
        cuda.max_memory_reserved.return_value = 20
        layers = {i: SimpleNamespace(cfg=SimpleNamespace(max_seq_len=32768), _chunk_stats=None)
                  for i in range(3, 40, 4)}
        state = SimpleNamespace(reset=Mock(), qsa={
            i: SimpleNamespace(k_cache=SimpleNamespace(shape=(32768,))) for i in layers})
        calls = []

        def prefill(ids, slot, *, prefill_chunk):
            self.assertIs(slot, state)
            self.assertEqual((len(ids), prefill_chunk), (length, 128))
            for j, layer in enumerate(layers.values()):
                layer._chunk_stats[0] += 10
                layer._chunk_stats[1] += j
            if fault == "prefill":
                raise KeyboardInterrupt("stop prefill")

        def generate(ids, slot, *, max_new_tokens, prefill_chunk, ignore_eos):
            self.assertIs(slot, state)
            self.assertEqual((len(ids), max_new_tokens, prefill_chunk, ignore_eos), (length, 3, 128, True))
            self.assertTrue(all(layer._chunk_stats is None for layer in layers.values()))
            run, arm = divmod(len(calls), 4)
            calls.append(tuple(getattr(model, name) for name in FLAGS))
            if fault == "decode":
                raise RuntimeError("stop decode")
            mismatch = run == 2 and arm == 3 and fault == "token"
            steps = [1., 3.] if arm else [2., 6.]
            if run == 1 and arm == 2 and fault in ("negative", "nan"):
                steps[0] = -1. if fault == "negative" else float("nan")
            return dict(tokens=[run, 3, 6 if mismatch else 5], prefill_ms=5.,
                        first_token_ms=7.5 if arm else 10., decode_step_ms=steps)

        model = SimpleNamespace(qsa=layers, new_state=lambda: state, prefill=prefill, generate=generate)

        def load(stack, weights, spec, options, *, max_len, threads):
            self.assertEqual((options.binary, options.expert_policy, max_len, threads, options.max_new_tokens),
                             (s14.STABLE, "static-b", 32768, 8, budget))
            options.dll_path = bridge
            options.dll_sha256 = "changed" if fault == "digest" else s14.SHA
            weights.leases = 40
            stack.callback(setattr, weights, "leases", 0)
            backends = [SimpleNamespace(children={1}, arena=True) for _ in range(2)]
            for backend in backends:
                stack.callback(backend.children.clear)
                if fault != "leak":
                    stack.callback(setattr, backend, "arena", None)
            return model, *backends

        errors = {"digest": (ValueError, "Bridge changed"), "leak": (ValueError, "Unreleased"),
                  "decode": (RuntimeError, "stop decode"), "prefill": (KeyboardInterrupt, "stop prefill")}
        invalid_time = fault in ("negative", "nan")
        # Keep main, engine, the timers, real ExitStacks and release checks. Substitute
        # the large model, OS telemetry and filesystem, including the output stream.
        output = StringIO()
        lib = Mock()
        for name in ("nvmlInit_v2", "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetMemoryInfo", "nvmlShutdown"):
            getattr(lib, name).return_value = 0
        with ExitStack() as stack:
            enter = stack.enter_context
            enter(patch.object(q7, "torch", SimpleNamespace(cuda=cuda)))
            enter(patch.multiple(q6, torch=Mock(), C=SimpleNamespace(), snapshot=lambda: dict(torch_live=0)))
            enter(patch.object(q6, "WeightStore", return_value=nullcontext(store)))
            check = enter(patch.object(q6, "verify_release", wraps=q6.verify_release))
            verify = enter(patch.object(perf.cli, "verify_bridge_binary", return_value=(bridge, s14.SHA)))
            enter(patch.object(perf.cli, "load_metadata", return_value=(None, Alphabet())))
            enter(patch.object(perf.cli, "load_model", load))
            enter(patch.object(perf.C, "CDLL", return_value=lib))
            enter(patch.object(perf, "perf_counter_ns", side_effect=range(0, 10**10, 50_000_000)))
            proc = enter(patch("subprocess.Popen", side_effect=AssertionError("unexpected subprocess")))
            enter(patch.object(Path, "mkdir", autospec=True))
            opened = enter(patch.object(Path, "open", autospec=True, return_value=nullcontext(output)))
            enter(patch("builtins.print"))
            expected = self.assertRaisesRegex(*errors[fault]) if fault in errors else nullcontext()
            with self.assertRaises((ValueError, RuntimeError)) if invalid_time else expected:
                perf.main(args)
            proc.assert_not_called()
            verify.assert_called_once_with(args.dll_dir, s14.STABLE)
            opened.assert_called_once_with(args.out / "report.json", "x", encoding="utf-8")
        report = json.loads(output.getvalue())
        self.assertEqual(report["prompt_length"], length)
        self.assertEqual(report["prompt_seed"], 17)
        self.assertEqual(report["clock"], "perf_counter_ns")
        self.assertEqual([c.args[0] for c in check.call_args_list], [report["initial"], report["released"]])
        for stage in ("initial", "released"):
            self.assertEqual(report[stage], dict(leases=0, children=0, torch_live=0,
                                                arenas=2 if stage == "released" and fault == "leak" else 0))
        self.assertTrue(all(layer._chunk_stats is None for layer in layers.values()))
        if mode == "ab" and fault != "digest":
            lib.nvmlShutdown.assert_called_once_with()
        else:
            lib.nvmlInit_v2.assert_not_called()
        if invalid_time:
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(report["error"])
        elif fault in errors:
            self.assertEqual(report["status"], "FAIL")
            self.assertIn(errors[fault][1], report["error"])
        elif mode == "empty-blocks":
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["overall"], dict(total_blocks=100, empty_blocks=45, empty_ratio=.45))
            for j, i in enumerate(layers):
                self.assertEqual(report["layers"][str(i)], dict(total_blocks=10, empty_blocks=j, empty_ratio=j/10))
        else:
            self.assertEqual(calls, [(False, False, True), (True, False, True),
                                     (True, True, True), (True, True, False)] * 3)
            self.assertEqual(state.reset.call_count, 12)
            self.assertEqual(report["status"], "TOKEN_MISMATCH" if fault else "PASS")
            self.assertIs(report["exact"], fault is None)
            rows = report["trials"]
            self.assertEqual(len(rows), 8)
            for i, row in enumerate(rows):
                run, arm = divmod(i, 4)
                self.assertEqual(row["arm"], ("baseline", "s12", "s12_s13a", "s12_s13ab")[arm])
                self.assertEqual((row["run"], row["tokens"][0]), (run + 1, run + 1))
                matches = not (i == 7 and fault == "token")
                self.assertEqual(row["token_matches"], [True, True, matches])
                self.assertIs(row["exact"], matches)
                self.assertEqual(row["total_ms"], 50)
                for key, change in (("ttft_improvement_pct", 25), ("decode_improvement_pct", 50),
                                    ("throughput_gain_pct", 100)):
                    self.assertAlmostEqual(row[key], change if arm else 0)

    def test_empty_blocks_report_failure_and_cleanup(self):
        for fault in (None, "digest", "prefill", "leak"):
            with self.subTest(fault=fault):
                self.run_script("empty-blocks", fault)

    def test_ab_warmup_pairwise_tokens_timings_and_cleanup(self):
        for fault in (None, "token", "decode"):
            with self.subTest(fault=fault):
                self.run_script("ab", fault)

    def test_ab_invalid_timings_leave_parseable_failure_report(self):
        for fault in ("negative", "nan"):
            with self.subTest(fault=fault):
                self.run_script("ab", fault)
