"""S2.1a segmented graph and benchmark contracts, without full-model weights."""
from contextlib import ExitStack, nullcontext, redirect_stderr
from dataclasses import replace
import gc
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
from threading import Event, current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, create_autospec, patch
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nanovllm.layers.qsa import QSAState, Qwen4QSA
from nanovllm.models import qwen4_q6 as engine
from scripts import qwen4_perf_s21 as perf
from tests import test_perf_s14 as s14
from tests import test_q4_qsa as q4
from tests import test_q7_qsa as q7tests
from tests.test_q7_engine import Alphabet
import qwen4_q7 as q7


CUDA = "cuda:0"
HAS_CUDA = torch.cuda.is_available()
INVALID = (0, 1, None, "true")
FLAGS = (False, True)
GRAPH = dict(fast_path=True, qsa_cuda_graph=True)


class GraphOps(TorchDispatchMode):
    """Record addresses only. Never read device values during capture."""
    def __init__(self):
        super().__init__()
        self.captured = []
        self.updates = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name
        if torch.cuda.is_current_stream_capturing():
            if name in ("aten::index_select", "aten::index_copy_"):
                self.captured.append((name, args[0].data_ptr(), args[1], args[2].data_ptr()))
            elif "attention" in name or name == "aten::slice":
                self.captured.append((name, args[0].data_ptr()))
        elif name in ("aten::copy_", "aten::fill_"):
            self.updates.append((name, args[0].data_ptr()))
        return func(*args, **(kwargs or {}))


class TensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def counts(self, layer, captures, replays):
        self.assertEqual((layer.cuda_graph_captures, layer.cuda_graph_replays), (captures, replays))


class SegmentTests(TensorTests):
    setUp = q7tests.Q7Tests.setUp
    fixture = q7tests.Q7Tests.fixture
    live = q7tests.Q7Tests.live

    def identical(self, actual, expected):
        self.assertEqual(actual.seq_len, expected.seq_len)
        self.assertIs(actual._index_valid, expected._index_valid)
        for name in ("k_cache", "v_cache", "indexer_k_raw", "indexer_k_pooled"):
            s14.exact(getattr(actual, name), getattr(expected, name))

    def test_validation_precedes_projections_and_state_writes(self):
        layer, x = self.fixture(indexer_top_k=8, compact_index_raw=True)
        state = QSAState.zeros(layer.cfg, "cpu")
        layer(x[:3], state)
        saved = state.clone()
        with patch.object(layer, "proj_index_k", wraps=layer.proj_index_k) as project:
            for bad in INVALID:
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "bool"):
                    layer(x[3:4], state, fast_path=True, qsa_cuda_graph=bad)
                self.identical(state, saved)
            project.assert_not_called()
        self.counts(layer, 0, 0)

    def test_default_and_ineligible_calls_use_eager(self):
        for device in q7tests.DEVICES:
            layer, x = self.fixture(device=device, indexer_top_k=8, compact_index_raw=True)
            state = QSAState.zeros(layer.cfg, device)
            ref = state.clone()
            for size, options in ((1, dict(fast_path=True)), (2, GRAPH),
                                  (1, dict(**GRAPH, return_intermediates=True)),
                                  (1, dict(qsa_cuda_graph=True)), (4, dict(**GRAPH, chunked_attn=True)),
                                  (1, dict(**GRAPH, sparse_decode=False))):
                with self.subTest(device=device, size=size, opts=options):
                    part = x[state.seq_len:state.seq_len + size]
                    eager = dict(options, qsa_cuda_graph=False)
                    expected = layer(part, ref, **eager)
                    actual = layer(part, state, **options)
                    if options.get("return_intermediates"):
                        self.assertEqual(actual[1].keys(), expected[1].keys())
                        for key in expected[1]:
                            s14.exact(actual[1][key], expected[1][key])
                        actual, expected = actual[0], expected[0]
                    s14.exact(actual, expected)
                    self.identical(state, ref)
                    self.counts(layer, 0, 0)
            if device == "cpu":
                state.reset()
                for row in x[:10].split(1):
                    self.assertTrue(layer(row, state, **GRAPH).isfinite().all())
                self.counts(layer, 0, 0)
            self.assertIsNone(layer._cuda_graph)

    @unittest.skipUnless(HAS_CUDA, "Synthetic CUDA tensors required")
    def test_capture_scope_dynamic_addresses_and_stream_handoff(self):
        caller = torch.cuda.Stream(device=CUDA)
        with torch.cuda.stream(caller):
            layer, x = self.fixture(device=CUDA)
            state = QSAState.zeros(layer.cfg, CUDA)
            state.k_cache.fill_(math.nan)
            state.v_cache.fill_(math.nan)
            layer(x[:3], state, fast_path=True)
            ref = state.clone()
            calls, waits = [], []
            wait, replay = torch.cuda.Stream.wait_stream, torch.cuda.CUDAGraph.replay

            def record_wait(stream, other):
                waits.append((stream, other))
                return wait(stream, other)

            def before_replay(graph):
                # Even a transient warmup write to the next live slot is a bug.
                self.identical(state, ref)
                return replay(graph)

            def trace(name, project):
                def run(t):
                    calls.append((name, torch.cuda.current_stream(), torch.cuda.is_current_stream_capturing()))
                    return project(t)
                return run

            ops = GraphOps()
            with ExitStack() as stack:
                for key in ("proj_q", "proj_k", "proj_v", "proj_o"):
                    stack.enter_context(patch.object(layer, key, trace(key, getattr(layer, key))))
                stack.enter_context(patch.object(torch.cuda.Stream, "wait_stream", record_wait))
                with patch.object(torch.cuda.CUDAGraph, "replay", before_replay), ops:
                    first = layer(x[3:4], state, **GRAPH)
                updates = GraphOps()
                previous = torch.cuda.get_sync_debug_mode()
                try:
                    torch.cuda.set_sync_debug_mode("error")
                    with updates:
                        second = layer(x[4:5], state, **GRAPH)
                finally:
                    torch.cuda.set_sync_debug_mode(previous)
            capture = layer.cuda_graph_stream
            self.assertNotIn(capture, (caller, torch.cuda.default_stream(CUDA)))
            self.assertLess(waits.index((capture, caller)), waits.index((caller, capture)))
            self.assertEqual([n for n, s, flag in calls if s == caller and not flag],
                             ["proj_q", "proj_o"] * 2)
            self.assertEqual([n for n, s, flag in calls if flag], ["proj_k", "proj_v"])
            for name in ("proj_k", "proj_v"):
                self.assertIn((name, capture, False), calls)
                self.assertIn((name, capture, True), calls)
            entry = layer._cuda_graph
            self.assertEqual((entry.pos_buf.device, entry.pos_buf.dtype, entry.pos_buf.tolist()),
                             (x.device, torch.int64, [4]))
            pos = entry.pos_buf.data_ptr()
            selects = [("aten::index_select", t.data_ptr(), 0, pos)
                       for t in (layer._cos_cache, layer._sin_cache)] * 2
            writes = [("aten::index_copy_", t.data_ptr(), 0, pos) for t in (state.k_cache, state.v_cache)]
            self.assertCountEqual([op for op in ops.captured if op[0] != "aten::slice"], selects + writes)
            for buf in (state.k_cache, state.v_cache, layer._cos_cache, layer._sin_cache):
                self.assertNotIn(("aten::slice", buf.data_ptr()), ops.captured)
            for buf in (entry.x_buf, entry.full_buf):
                self.assertIn(("aten::copy_", buf.data_ptr()), updates.updates)
            self.assertIn(("aten::fill_", pos), updates.updates)
            self.counts(layer, 1, 2)
            for actual, row in zip((first, second), x[3:5].split(1)):
                s14.exact(actual, layer(row, ref, fast_path=True))
            self.identical(state, ref)

    @unittest.skipUnless(HAS_CUDA, "Synthetic CUDA tensors required")
    def test_one_capture_across_2048_reset_and_inference_contexts(self):
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                layer, x = self.fixture(2060, CUDA, dtype, compact_index_raw=True)
                x = x.to(dtype)
                state = QSAState.zeros(layer.cfg, CUDA)
                state.k_cache.fill_(math.nan)
                state.v_cache.fill_(math.nan)
                for part in x[:2046].split(128):
                    layer(part, state, **GRAPH)
                self.counts(layer, 0, 0)
                ref = state.clone()
                for step, row in enumerate(x[2046:2053].split(1), 1):
                    expected = layer(row, ref, fast_path=True)
                    with torch.inference_mode(step % 2 == 1), \
                            patch.object(layer, "_decode_indices", wraps=layer._decode_indices) as sparse:
                        actual = layer(row, state, **GRAPH)
                    self.assertEqual(state.seq_len, 2046 + step)
                    self.assertEqual(sparse.call_count, int(state.seq_len > 2048))
                    s14.exact(actual, expected)
                    self.identical(state, ref)
                    self.counts(layer, 1, step)
                state.reset()
                ref.reset()
                for step, row in enumerate(x[50:55].split(1), 8):
                    s14.exact(layer(row, state, **GRAPH), layer(row, ref, fast_path=True))
                    self.identical(state, ref)
                    self.counts(layer, 1, step)

    @unittest.skipUnless(HAS_CUDA, "Synthetic CUDA tensors required")
    def test_rebind_state_cache_object_storage_and_expired_weakrefs(self):
        layer, x = self.fixture(device=CUDA)
        state = QSAState.zeros(layer.cfg, CUDA)
        ref = state.clone()

        def check(step):
            row = x[step:step+1]
            s14.exact(layer(row, state, **GRAPH), layer(row, ref, fast_path=True))
            self.identical(state, ref)
            self.counts(layer, step, step)

        check(1)
        old = state
        state = replace(old)  # Same tensors and addresses, different state.
        check(2)
        self.assertEqual(old.seq_len, 1)
        for step, name in enumerate(("k_cache", "v_cache"), 3):
            buf = getattr(state, name)
            saved = buf.clone()
            setattr(state, name, buf.clone())
            check(step)
            s14.exact(buf, saved)
        state.k_cache = state.k_cache.view_as(state.k_cache)
        check(5)  # New Tensor object at the same address.
        saved = state.v_cache.detach()
        state.v_cache.set_(saved.clone())
        check(6)  # Same Tensor object at a different address.
        refs = [weakref.ref(t) for t in (state, state.k_cache, state.v_cache)]
        del state
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        state = QSAState.zeros(layer.cfg, CUDA)
        ref = state.clone()
        check(7)
        layer.clear_cuda_graphs()
        self.assertIsNone(layer._cuda_graph)
        self.counts(layer, 7, 7)
        check(8)

    @unittest.skipUnless(HAS_CUDA, "Synthetic CUDA tensors required")
    def test_clear_before_changing_bound_weights_and_reusing_slot(self):
        layer, x = self.fixture(device=CUDA)
        state = QSAState.zeros(layer.cfg, CUDA)
        layer(x[:1], state, **GRAPH)
        layer.clear_cuda_graphs()
        state.reset()
        layer.attn_k_norm = torch.zeros_like(layer.attn_k_norm)
        ref = state.clone()
        for row in x[1:3].split(1):
            s14.exact(layer(row, state, **GRAPH), layer(row, ref, fast_path=True))
            self.identical(state, ref)
        self.counts(layer, 2, 3)

    @unittest.skipUnless(HAS_CUDA, "Synthetic CUDA tensors required")
    def test_warmup_and_capture_failure_leave_no_graph_or_writes(self):
        for projection, in_capture in product(("proj_k", "proj_v"), FLAGS):
            with self.subTest(projection=projection, capturing=in_capture):
                layer, x = self.fixture(device=CUDA, indexer_top_k=8, compact_index_raw=True)
                state = QSAState.zeros(layer.cfg, CUDA)
                state.k_cache.fill_(math.nan)
                state.v_cache.fill_(math.nan)
                layer(x[:7], state, fast_path=True)
                saved = state.clone()
                original = getattr(layer, projection)
                caller = torch.cuda.current_stream()
                warm = 0

                def fail(t):
                    nonlocal warm
                    capturing = torch.cuda.is_current_stream_capturing()
                    if not capturing:
                        warm += 1
                    if capturing == in_capture and (capturing or warm == 2):
                        raise RuntimeError("projection fault")
                    return original(t)

                with patch.object(layer, projection, fail), self.assertRaisesRegex(RuntimeError, "projection fault"):
                    layer(x[7:8], state, **GRAPH)
                self.assertEqual(torch.cuda.current_stream(), caller)
                self.assertFalse(torch.cuda.is_current_stream_capturing())
                self.assertIsNone(layer._cuda_graph)
                self.counts(layer, 0, 0)
                self.identical(state, saved)
                s14.exact(layer(x[8:9], state, **GRAPH), layer(x[8:9], saved, fast_path=True))
                self.identical(state, saved)
                self.counts(layer, 1, 1)

    @unittest.skipUnless(HAS_CUDA, "Synthetic CUDA tensors required")
    def test_failed_output_projection_keeps_committed_prefix_and_retries(self):
        layer, x = self.fixture(device=CUDA, indexer_top_k=8, compact_index_raw=True)
        state = QSAState.zeros(layer.cfg, CUDA)
        layer(x[:10], state, fast_path=True)
        layer(x[10:11], state, **GRAPH)
        saved = state.clone()
        with patch.object(layer, "proj_o", q7tests.fail_projection), \
                self.assertRaisesRegex(RuntimeError, "projection interrupted"):
            layer(x[11:12], state, **GRAPH)
        self.counts(layer, 1, 2)
        # Only the prefix is committed. Retry must overwrite the failed row.
        self.live(state, saved)
        s14.exact(state.indexer_k_pooled, saved.indexer_k_pooled)
        s14.exact(state.indexer_k_raw, saved.indexer_k_raw)
        s14.exact(layer(x[12:13], state, **GRAPH), layer(x[12:13], saved, fast_path=True))
        self.identical(state, saved)
        self.counts(layer, 1, 3)


class ModelTests(TensorTests):
    state_equal = s14.StateChecks.state_equal

    def resident(self, device, **options):
        # Supply real-shaped, shared dense weights and synthetic packed projections.
        data = q4.ResidentTests().resident(True)
        store = data.bank.store = object()
        data.bank.live = lambda: None
        data.bank.backend = SimpleNamespace(device=torch.device(device))
        dense = {name: t.float().to(device) for name, t in data.dense.items()}
        for table in (dense, data.bank.ts):
            base = tuple(table.items())
            for i in range(7, 40, 4):
                table.update({k.replace("blk.3.", f"blk.{i}."): v for k, v in base})
        resident = Mock(spec=engine.Q6Resident, bank=data.bank, dense=dense)
        cpu = Mock(spec=engine.Q6Backend, gpu=False)
        ple = SimpleNamespace(lookup_fn=None, cfg=SimpleNamespace(n_heads=1))
        with patch.object(engine.Qwen4PLE, "from_resident", return_value=ple), \
                patch.object(engine, "Q6ExpertLayer", return_value=nullcontext(SimpleNamespace(slots=0))):
            return engine.Qwen4Q6Model.from_resident(store, resident, cpu, engine._TOPOLOGY,
                                                     max_seq_len=32, **options)

    def test_from_resident_and_property_default_and_strict_bool(self):
        with self.resident("cpu") as model:
            self.assertIs(model.qsa_cuda_graph, False)
            self.assertIsNone(model._cuda_graph_pool)
            store = model._store
            resident = Mock(spec=engine.Q6Resident, bank=model.bank)
            cpu = Mock(spec=engine.Q6Backend, gpu=False)
            for value, bad in product(FLAGS, INVALID):
                model.qsa_cuda_graph = value
                with self.subTest(bad=bad, current=value):
                    with self.assertRaisesRegex(ValueError, "bool"):
                        model.qsa_cuda_graph = bad
                    self.assertIs(model.qsa_cuda_graph, value)
                    with self.assertRaisesRegex(ValueError, "bool"):
                        engine.Qwen4Q6Model.from_resident(store, resident, cpu, engine._TOPOLOGY,
                                                         qsa_cuda_graph=bad)
            resident.live.assert_not_called()

    def test_old_forward_and_autospec_receive_only_supported_options(self):
        with patch.multiple(engine, _GDN=(0, 1, 2), _QSA=(3, 7)), s14.small_model() as model:
            real = model.qsa[3]

            def legacy(x, state, *, fast_path, sparse_decode, chunked_attn):
                return real.forward(x, state, fast_path=fast_path, sparse_decode=sparse_decode,
                                    chunked_attn=chunked_attn)

            model.qsa_cuda_graph = True
            for fast, auto in product(FLAGS, FLAGS):
                with self.subTest(fast=fast, autospec=auto):
                    model.fast_dispatch = fast
                    state, ref = model.new_state(), model.new_state()
                    expected = model.forward_chunk([1], ref)
                    forward = create_autospec(legacy, side_effect=legacy) if auto else legacy
                    with patch.dict(model.qsa, {3: SimpleNamespace(cfg=real.cfg, forward=forward)}):
                        s14.exact(model.forward_chunk([1], state), expected)
                    if auto:
                        forward.assert_called_once()
                        self.assertEqual(forward.call_args.kwargs,
                                         dict(fast_path=True, sparse_decode=True, chunked_attn=True))
                    self.state_equal(state, ref)

    @unittest.skipUnless(HAS_CUDA, "Synthetic CUDA tensors required")
    def test_native_dispatch_no_qsa_reflection_and_transaction_rollback(self):
        signature = engine.signature

        def checked_signature(fn):
            # The synthetic bank is a subclass whose own signature is checked separately.
            if fn is Qwen4QSA.forward or isinstance(getattr(fn, "__self__", None), Qwen4QSA):
                raise AssertionError("reflected a native QSA call")
            return signature(fn)

        for fast in FLAGS:
            with self.subTest(fast=fast), patch.multiple(engine, _GDN=(0, 1, 2), _QSA=(3, 7)), \
                    s14.small_model(CUDA) as model, patch.object(engine, "signature", checked_signature):
                model.fast_dispatch = fast
                state = model.new_state()
                model.prefill([4] * 7, state)
                before, ref, version = state.clone(), state.clone(), state._version
                expected = model.forward_chunk([6], ref)
                for layer in model.qsa.values():
                    self.counts(layer, 0, 0)
                model.qsa_cuda_graph = True

                def fail(_):
                    self.assertEqual((state.qsa[3].seq_len, state.qsa[7].seq_len), (8, 7))
                    raise TypeError("after replay")

                with patch.object(model, "_fast_layers", wraps=model._fast_layers) as dispatch:
                    with patch.object(model.qsa[7], "proj_o", fail), self.assertRaisesRegex(TypeError, "after replay"):
                        model.forward_chunk([5], state)
                    self.state_equal(state, before)
                    self.assertEqual(state._version, version)
                    for layer in model.qsa.values():
                        self.counts(layer, 1, 1)
                    s14.exact(model.forward_chunk([6], state), expected)
                    self.assertEqual(dispatch.call_count, 2 * int(fast))
                self.state_equal(state, ref)
                for layer in model.qsa.values():
                    self.counts(layer, 1, 2)

    @unittest.skipUnless(HAS_CUDA, "Synthetic CUDA tensors required")
    def test_request_real_generate_reuses_graphs_across_abba(self):
        # Cross the reduced fixture's fast/sparse threshold on every request.
        with patch.object(engine, "_GDN", (0, 1, 2)), s14.small_model(CUDA) as model:
            pool, stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream(device=CUDA)
            for layer in model.qsa.values():
                layer.cuda_graph_pool, layer.cuda_graph_stream = pool, stream
            state = model.new_state()
            reference = None
            for enabled, captures, replays in ((False, 0, 0), (True, 1, 3), (True, 1, 6), (False, 1, 6)):
                row = perf.request(model, state, list(range(1, 8)), 4, enabled)
                self.assertEqual(state.seq_len, 10)
                self.assertEqual(row["layers"], {i: dict(captures=captures, replays=replays)
                                                 for i in range(3, 40, 4)})
                if reference is None:
                    reference = row["tokens"], state.clone()
                self.assertEqual(row["tokens"], reference[0])
                self.state_equal(state, reference[1])

    @unittest.skipUnless(HAS_CUDA, "Synthetic CUDA tensors required")
    def test_ten_layers_one_pool_one_stream_and_full_release(self):
        def exercise():
            with patch.object(torch.cuda, "graph_pool_handle", wraps=torch.cuda.graph_pool_handle) as pools, \
                    self.resident(CUDA, qsa_cuda_graph=True) as model:
                self.assertIs(model.qsa_cuda_graph, True)
                layers = list(model.qsa.values())
                self.assertEqual(len(layers), 10)
                states = [QSAState.zeros(layer.cfg, CUDA) for layer in layers]
                refs = [state.clone() for state in states]
                stream = model._cuda_graph_stream
                self.assertNotIn(stream, (None, torch.cuda.default_stream(CUDA)))
                for step in (1, 2):
                    for i, (layer, state, ref) in enumerate(zip(layers, states, refs)):
                        self.assertIs(layer.cuda_graph_pool, model._cuda_graph_pool)
                        self.assertIs(layer.cuda_graph_stream, stream)
                        x = torch.full((1, 2048), (i + step) / 64, device=CUDA)
                        s14.exact(layer(x, state, **GRAPH), layer(x, ref, fast_path=True))
                        self.counts(layer, 1, step)
                        self.assertEqual(layer._cuda_graph.graph.pool(), model._cuda_graph_pool)
                pools.assert_called_once_with()
                layers[0].clear_cuda_graphs()
                self.assertIsNone(layers[0]._cuda_graph)
            self.assertTrue(all(layer._cuda_graph is None for layer in layers))
            self.assertFalse(model.qsa)
            self.assertIsNone(model._cuda_graph_pool)
            self.assertIsNone(model._cuda_graph_stream)

        exercise()
        gc.collect()
        torch.cuda.synchronize()
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        self.assertEqual(torch.cuda.memory_allocated(), 0)
        self.assertEqual(torch.cuda.memory_reserved(), 0)


class TrialState:
    def __init__(self, layers):
        self.qsa = {i: SimpleNamespace(k_cache=SimpleNamespace(shape=(layer.cfg.max_seq_len,)))
                    for i, layer in layers.items()}
        self.seq_len = -1

    def reset(self):
        self.seq_len = 0


class TrialModel:
    """Stand in for the 35B generator at the benchmark boundary."""
    def __init__(self, capacity, trace, fault=None):
        self.trace, self.fault = trace, fault
        self.qsa = {i: SimpleNamespace(cfg=SimpleNamespace(max_seq_len=capacity),
                                       cuda_graph_captures=0, cuda_graph_replays=0)
                    for i in range(3, 40, 4)}
        self.logits = None

    def new_state(self):
        state = TrialState(self.qsa)
        self.trace.refs.append(weakref.ref(state))
        return state

    def prefill(self, ids, state, *, prefill_chunk):
        if (state.seq_len, len(ids), prefill_chunk) != (0, 2046, 128):
            raise AssertionError("Unexpected boundary prefill")
        state.seq_len += len(ids)
        seed = 1 if self.fault == "seed" and self.qsa_cuda_graph else 2
        logits = torch.eye(3)[seed:seed+1]
        self.logits = weakref.ref(logits)
        return logits

    def generate(self, ids, state, *, max_new_tokens, prefill_chunk, ignore_eos, on_token):
        if self.logits is not None and (self.logits() is not None or ids not in ([1], [2])):
            raise AssertionError("Logits retained or wrong seed")
        trace, fault, enabled = self.trace, self.fault, self.qsa_cuda_graph
        trace.calls.append((len(ids), state.seq_len, max_new_tokens, prefill_chunk, ignore_eos, enabled))
        tokens = list(range(max_new_tokens))
        for step, token in enumerate(tokens):
            rows = len(ids) if step == 0 else 1
            for offset in range(0, rows, prefill_chunk):
                chunk = min(rows - offset, prefill_chunk)
                state.seq_len += chunk
                if enabled and chunk == 1:
                    for layer in self.qsa.values():
                        if not layer.cuda_graph_replays:
                            layer.cuda_graph_captures += 1
                        layer.cuda_graph_replays += 1
            if on_token:
                trace.step = step
                on_token(token)
                if fault == "interrupt" and step == 6:
                    raise KeyboardInterrupt("capture interrupted")

        ms = 2. if enabled else 4.
        if max_new_tokens == 64 and len(trace.calls) <= 4:
            ms = 999.  # Cold ABBA round must be excluded.
        steps = [80., 40.] + [ms] * (max_new_tokens - 3)
        result = dict(tokens=tokens, decode_step_ms=steps, prefill_ms=8., first_token_ms=9.)
        if enabled:
            if fault in ("captures", "replays"):
                setattr(self.qsa[39], "cuda_graph_" + fault, 0)
            elif fault == "cursor":
                state.seq_len -= 1
            elif fault == "tokens":
                tokens[-1] += 1
            elif fault == "short":
                steps.pop()
            elif fault == "truncated":
                tokens.pop()
            elif fault == "zero":
                steps[:] = [0.] * len(steps)
            elif fault in ("negative", "nan", "inf"):
                steps[1] = {"negative": -1., "nan": math.nan, "inf": math.inf}[fault]
            elif fault in ("prefill_ms", "first_token_ms"):
                result[fault] = math.inf
        return result


class BenchmarkTests(unittest.TestCase):
    def args(self, mode, *opts):
        return perf.build_parser().parse_args(
            ["--mode", mode, "--out", "unused", "--runs", "unused-runs", *opts])

    def test_parser_bounds_and_exclusive_output(self):
        for bad in (("unknown",), ("ab-long", "--length", "2048"), ("ab-short", "--pair", "2"),
                    ("ab-long", "--max-new-tokens", "nan")):
            with self.subTest(bad=bad), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                self.args(*bad)
            self.assertEqual(error.exception.code, 2)
        for bad in (("ab-short", "--pairs", "0"), ("ab-short", "--warmup-pairs", "-1"),
                    ("ab-long", "--max-new-tokens", "3"), ("ab-long", "--max-new-tokens", "30720"),
                    ("ab-short", "--qsa-cuda-graph"), ("boundary", "--qsa-cuda-graph"),
                    ("ab-long", "--qsa-cuda-graph")):
            with self.subTest(bad=bad), patch.object(perf.cli, "resolve_paths") as resolve, \
                    self.assertRaises(ValueError):
                perf.main(self.args(*bad))
            resolve.assert_not_called()
        args = self.args("ab-long", "--length", "16384", "--max-new-tokens", "4")
        with patch.object(Path, "mkdir", autospec=True, side_effect=FileExistsError) as mkdir, \
                patch.object(Path, "open") as opened, self.assertRaises(FileExistsError):
            perf.main(args)
        mkdir.assert_called_once_with(args.out, parents=True, exist_ok=False)
        opened.assert_not_called()

    def test_nvml_interior_peak_and_headroom_threshold(self):
        caller = current_thread()
        for low in (1280 * 2**20, 1280 * 2**20 - 1):
            sampled = Event()

            def read():
                if current_thread() is caller:
                    return 100, 2048 * 2**20
                sampled.set()
                return 500, low

            with perf.memory_sample(Mock(), read) as memory:
                self.assertTrue(sampled.wait(3))
            self.assertEqual(memory["nvml_sampled_peak"], 500)
            self.assertEqual(memory["nvml_min_free"], low)
            self.assertEqual(memory["min_free_mib"], low / 2**20)
            self.assertIs(memory["headroom_pass"], low >= 1280 * 2**20)

    def run_script(self, mode, *opts, fault=None, error=None):
        args = self.args(mode, *opts)
        q6 = q7.q6
        trace = SimpleNamespace(refs=[], calls=[], window=[])
        store, output = SimpleNamespace(leases=0), StringIO()
        bridge = Path(s14.STABLE)
        cuda = Mock()
        cuda.max_memory_allocated.return_value = 100
        cuda.max_memory_reserved.return_value = 200
        cuda.nvtx.range_push.side_effect = lambda name: trace.window.append((name, trace.step))
        cuda.nvtx.range_pop.side_effect = lambda: trace.window.append(("pop", trace.step))

        def load(stack, weights, spec, options, *, max_len, threads):
            self.assertEqual((options.binary, options.expert_policy, options.prefill_chunk, threads),
                             (s14.STABLE, "static-b", 128, 8))
            options.dll_path = bridge
            options.dll_sha256 = "changed" if fault == "digest" else s14.SHA
            weights.leases = 40
            stack.callback(setattr, weights, "leases", 0)
            model = TrialModel(max_len, trace, fault)
            trace.refs.append(weakref.ref(model))
            backends = [SimpleNamespace(children=set(), arena=True) for _ in range(2)]
            for backend in backends:
                stack.callback(setattr, backend, "arena", fault == "leak")
            return model, *backends

        def snapshot():
            return dict(torch_live=sum(ref() is not None for ref in trace.refs),
                        torch_reserved=int(fault == "reserved" and bool(trace.refs)))

        def sample(handle, ptr):
            ptr._obj.used = (400 if len(trace.calls) == 1 else 100) * 2**20
            low = 1279 if fault == "low" else 1280
            ptr._obj.free = (low if len(trace.calls) == 2 else 3000) * 2**20
            return 0

        lib = Mock()
        lib.nvmlInit_v2.return_value = lib.nvmlDeviceGetHandleByIndex_v2.return_value = 0
        lib.nvmlDeviceGetMemoryInfo.side_effect = sample
        lib.nvmlShutdown.return_value = 0
        # Keep the script, metric aggregation, release checks and JSON serialization real.
        with ExitStack() as stack:
            enter = stack.enter_context
            enter(patch.object(q7, "torch", SimpleNamespace(cuda=cuda)))
            enter(patch.multiple(q6, torch=Mock(), C=SimpleNamespace(), snapshot=snapshot))
            enter(patch.object(q6, "WeightStore", return_value=nullcontext(store)))
            verify = enter(patch.object(q6, "verify_release", wraps=q6.verify_release))
            check = enter(patch.object(perf.cli, "verify_bridge_binary", return_value=(bridge, s14.SHA)))
            enter(patch.object(perf.cli, "load_metadata", return_value=(None, Alphabet())))
            enter(patch.object(perf.cli, "load_model", load))
            enter(patch.object(q6.q5, "build_length_prompt", side_effect=lambda tok, size: [1] * size))
            enter(patch.object(q6.q5, "frozen_cases", return_value=({"zh": [2] * 7, "code": [3] * 128}, None)))
            enter(patch.object(perf.C, "CDLL", return_value=lib))
            enter(patch.object(perf, "perf_counter_ns", side_effect=range(0, 10**12, 10**9)))
            process = enter(patch("subprocess.Popen", side_effect=AssertionError("unexpected subprocess")))
            enter(patch.object(Path, "mkdir", autospec=True))
            opened = enter(patch.object(Path, "open", autospec=True, return_value=nullcontext(output)))
            dumps = enter(patch.object(json, "dumps", wraps=json.dumps))
            enter(patch("builtins.print"))
            with self.assertRaisesRegex(*error) if error else nullcontext():
                perf.main(args)
            process.assert_not_called()
            check.assert_called_once_with(args.dll_dir, s14.STABLE)
            opened.assert_called_once_with(args.out / "report.json", "x", encoding="utf-8")
            self.assertIs(dumps.call_args.kwargs["allow_nan"], False)

        report = json.loads(output.getvalue(), parse_constant=self.fail)
        self.assertEqual(report["clock"], "perf_counter_ns")
        self.assertEqual(report["mode"], mode)
        self.assertEqual([call.args[0] for call in verify.call_args_list], [report["initial"], report["released"]])
        self.assertEqual(report["released"], dict(leases=0, children=0, torch_live=0,
                                                  torch_reserved=int(fault == "reserved"),
                                                  arenas=2 if fault == "leak" else 0))
        self.assertTrue(all(ref() is None for ref in trace.refs))
        if mode == "nsys-capture" or fault == "digest":
            lib.nvmlInit_v2.assert_not_called()
        else:
            lib.nvmlShutdown.assert_called_once_with()
        if error:
            self.assertEqual(report["status"], "FAIL")
            self.assertRegex(report["error"], error[1])
        else:
            self.assertEqual(report["status"], "HEADROOM_MISSED" if fault == "low" else "PASS")
            if mode != "nsys-capture":
                self.assertIs(report["exact"], True)
                self.assertEqual(report["nvml_peak_bytes"], 400 * 2**20)
                self.assertEqual(report["min_free_mib"], 1279 if fault == "low" else 1280)
                self.assertIs(report["headroom_pass"], fault != "low")
        return report, trace

    def test_short_abba_excludes_warmup_counts_singleton_prefill(self):
        report, trace = self.run_script("ab-short", "--pairs", "2", "--warmup-pairs", "1")
        self.assertEqual(report["config"]["max_len"], 1024)
        expected = []
        for name, size in (("513", 513), ("zh", 7), ("code", 128)):
            case = report["cases"][name]
            self.assertEqual((case["order"], case["prompt_length"]), ("ABBA", size))
            self.assertEqual(len(case["requests"]), 12)
            for i, (arm, row) in enumerate(zip("ABBA" * 3, case["requests"])):
                expected.append((size, 0, 64, 128, True, arm == "B"))
                self.assertEqual((row["arm"], row["warmup"], row["cycle"]), (arm, i < 4, i // 4))
                self.assertEqual(row["replays_per_layer"], (64 if size == 513 else 63) if arm == "B" else 0)
                self.assertEqual(row["token_matches"], [True] * 64)
                self.assertEqual((row["total_ms"], row["prefill_ms"], row["ttft_ms"]), (1000., 8., 9.))
            for arm, ms in (("A", 4.), ("B", 2.)):
                summary = case[arm]
                self.assertEqual((summary["samples"], summary["count"], summary["median_ms"]), (4, 252, ms))
                self.assertAlmostEqual(summary["mean_ms"], (120 + 61 * ms) / 63)
            self.assertEqual(case["delta_B_minus_A"]["median_ms"], -2.)
        self.assertEqual(trace.calls, expected)

    def test_long_prompt_budget_and_step_2_plus(self):
        for length, budget, fault in ((32768, 32, None), (8192, 4, "low")):
            with self.subTest(length=length):
                report, trace = self.run_script("ab-long", "--length", str(length),
                                                "--max-new-tokens", str(budget), fault=fault)
                size = min(length, 32768 - budget)
                self.assertEqual(report["config"]["max_len"], size + budget)
                self.assertEqual(trace.calls, [(size, 0, budget, 128, True, flag) for flag in FLAGS])
                case = report["cases"][str(size)]
                self.assertEqual(case["order"], "AB")
                for arm, ms in (("A", 4.), ("B", 2.)):
                    self.assertEqual(case[arm]["count"], budget - 1)
                    self.assertEqual(case[arm]["step_2_plus"], dict(count=budget - 3, mean_ms=ms,
                                                                   median_ms=ms, tok_s=1000 / ms))

    def test_boundary_seed_and_exact_layer_counters(self):
        report, trace = self.run_script("boundary")
        self.assertEqual(report["config"]["max_len"], 8192)
        self.assertEqual(trace.calls, [(1, 2046, 8, 128, True, flag) for flag in FLAGS])
        for i, row in enumerate(report["cases"]["2046"]["requests"]):
            self.assertEqual(row["boundary_seed"], 2)
            self.assertEqual(row["layers"], {str(k): dict(captures=i, replays=8*i) for k in range(3, 40, 4)})

    def test_nsys_five_hot_steps_and_pop_on_interrupt(self):
        for flag in FLAGS:
            opts = ("--qsa-cuda-graph",) if flag else ()
            report, trace = self.run_script("nsys-capture", *opts)
            self.assertEqual(trace.calls, [(513, 0, budget, 128, True, flag) for budget in (16, 12)])
            self.assertEqual(trace.window, [("capture_window", 4), ("pop", 9)])
            for key, n in (("warmup", 16), ("capture", 28)):
                self.assertEqual(report[key]["layers"], {str(i): dict(captures=int(flag), replays=n * flag)
                                                         for i in range(3, 40, 4)})
        _, trace = self.run_script("nsys-capture", fault="interrupt", error=(KeyboardInterrupt, "interrupted"))
        self.assertEqual(trace.window, [("capture_window", 4), ("pop", 6)])

    def test_invalid_timings_fail_with_strict_json_and_release(self):
        for fault in ("negative", "zero", "nan", "inf", "prefill_ms", "first_token_ms"):
            with self.subTest(fault=fault):
                self.run_script("ab-long", fault=fault, error=(ValueError, "finite positive"))
        for end in (0, -1, math.nan, math.inf):
            trace = SimpleNamespace(calls=[], refs=[])
            model = TrialModel(1024, trace)
            with self.subTest(end=end), patch.object(perf, "perf_counter_ns", side_effect=[0, end]), \
                    self.assertRaisesRegex(ValueError, "total_ms"):
                perf.request(model, model.new_state(), [1], 4, False)

    def test_reject_counter_token_cursor_and_cleanup_errors(self):
        for fault, kind, msg in (
                ("short", RuntimeError, "Incomplete generation"), ("truncated", RuntimeError, "Incomplete generation"),
                ("captures", RuntimeError, "graph counts at 39"), ("replays", RuntimeError, "graph counts at 39"),
                ("cursor", RuntimeError, "boundary cursor"), ("tokens", ValueError, "Token mismatch"),
                ("seed", ValueError, "Token mismatch"), ("leak", ValueError, "Unreleased resources"),
                ("reserved", ValueError, "CUDA memory still reserved"), ("digest", ValueError, "Bridge changed")):
            with self.subTest(fault=fault):
                self.run_script("boundary", fault=fault, error=(kind, msg))
        with self.assertRaisesRegex(ValueError, "ten QSA"):
            perf.counts(SimpleNamespace(qsa=dict.fromkeys(range(9))))
