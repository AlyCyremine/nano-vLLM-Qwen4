"""Q6 WP-B1 fast-path contracts, including state reuse and failed appends."""

from dataclasses import replace
from functools import partial
import unittest

import torch
from torch.nn import functional as F

from nanovllm.layers.ple import PLEConfig, PLEState, Qwen4PLE
from nanovllm.layers.qsa import QSAConfig, QSAState, Qwen4QSA, _packed_linear
from tests import test_q4_qsa


DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class LayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.generator = torch.Generator().manual_seed(612)

    def randn(self, device, *shape):
        return torch.randn(*shape, generator=self.generator).to(device)

    def linear(self, device, inputs, outputs):
        weight = self.randn(device, outputs, inputs) / inputs**0.5
        return partial(F.linear, weight=weight)


class QSATests(LayerTests):
    def model(self, device, length, dtype=torch.float32):
        cfg = QSAConfig(hidden_size=32, num_heads=6, num_kv_heads=2, head_dim=64,
                        rotary_dim=32, indexer_head_dim=48, indexer_n_head=2,
                        indexer_top_k=8, max_seq_len=length, kv_dtype=dtype)
        h, d, i = cfg.hidden_size, cfg.head_dim, cfg.indexer_head_dim
        return Qwen4QSA(
            cfg, self.linear(device, h, 2 * cfg.num_heads * d),
            self.linear(device, h, cfg.num_kv_heads * d),
            self.linear(device, h, cfg.num_kv_heads * d),
            self.linear(device, cfg.num_heads * d, h),
            self.linear(device, h, cfg.indexer_n_head * i), self.linear(device, h, i),
            *[self.randn(device, width).abs() for width in (d, d, i, i)],
        )

    def assert_live(self, actual, expected):
        self.assertEqual(actual.seq_len, expected.seq_len)
        self.assertIs(actual._index_valid, expected._index_valid)
        n = actual.seq_len
        for name in ("k_cache", "v_cache", "indexer_k_raw", "indexer_k_pooled"):
            count = n // actual.cfg.compress_ratio if name == "indexer_k_pooled" else n
            exact(getattr(actual, name)[:count], getattr(expected, name)[:count])

    def test_rope_cache_and_default_trace(self):
        for device in DEVICES:
            with self.subTest(device=device):
                model = self.model(device, 19)
                cfg = model.cfg
                pos = torch.arange(cfg.max_seq_len, device=device)
                angles = pos[:, None, None] * model._inv_freq
                exact(model._cos_cache, angles.cos())
                exact(model._sin_cache, angles.sin())
                x = self.randn(device, 5, cfg.num_heads, cfg.head_dim)
                norm = F.rms_norm(x, (cfg.head_dim,), model.attn_q_norm, cfg.eps)
                a, b, tail = norm.split((16, 16, 32), dim=-1)
                cos, sin = angles[14:].cos(), angles[14:].sin()
                expected = torch.cat((a * cos - b * sin, b * cos + a * sin, tail), -1)
                for positions in (slice(14, 19), pos[14:]):
                    exact(model._norm_rope(x, model.attn_q_norm, positions), expected)

                states = [QSAState.zeros(cfg, device) for _ in range(3)]
                inputs = self.randn(device, 19, cfg.hidden_size)
                for start, end in ((0, 1), (1, 3), (3, 8), (8, 19)):
                    chunk = inputs[start:end]
                    out, trace = model(chunk, states[0], return_intermediates=True)
                    for state, fast in zip(states[1:], (False, True)):
                        other, details = model(chunk, state, fast_path=fast, return_intermediates=True)
                        exact(other, out)
                        exact(details, trace)
                        self.assert_live(state, states[0])

    def test_sdpa_causality_gqa_and_index_threshold(self):
        for device in DEVICES:
            for dtype in (torch.float16, torch.float32):
                for length in (8, 19):
                    with self.subTest(device=device, dtype=dtype, length=length):
                        model = self.model(device, length, dtype)
                        cfg = model.cfg
                        x = self.randn(device, length, cfg.hidden_size)
                        fast = QSAState.zeros(cfg, device)
                        explicit = fast.clone()
                        # First prefill, offset prefill, decode, and a pool spanning calls.
                        for start, end in ((0, 3), (3, 5), (5, 6), (6, 8), (8, 9), (9, 19)):
                            if start == length:
                                break
                            chunk = x[start:end]
                            expected = model(chunk, explicit)
                            actual = model(chunk, fast, fast_path=True)
                            self.assertEqual(fast.seq_len, end)
                            if end <= cfg.indexer_top_k:
                                torch.testing.assert_close(actual, expected)
                            else:
                                exact(actual, expected)
                            if length > cfg.indexer_top_k:
                                self.assertTrue(fast._index_valid)
                                self.assert_live(fast, explicit)
                                if end == cfg.indexer_top_k:
                                    # A trace request must see the pools built by fast prefill.
                                    switched = fast.clone()
                                    reference = explicit.clone()
                                    for stop in (end + 1, 12):
                                        next_chunk = x[switched.seq_len:stop]
                                        expected_trace = model(next_chunk, reference, return_intermediates=True)
                                        actual_trace = model(next_chunk, switched, return_intermediates=True)
                                        exact(actual_trace, expected_trace)
                                        self.assert_live(switched, reference)
                            else:
                                self.assertFalse(fast._index_valid)
                                exact(fast.k_cache[:end], explicit.k_cache[:end])
                                exact(fast.v_cache[:end], explicit.v_cache[:end])
                                self.assertEqual(fast.indexer_k_raw.count_nonzero().item(), 0)
                                self.assertEqual(fast.indexer_k_pooled.count_nonzero().item(), 0)

    def test_index_lifecycle_and_switch_rejection(self):
        for device in DEVICES:
            with self.subTest(device=device):
                model = self.model(device, 8)
                state = QSAState.zeros(model.cfg, device)
                self.assertIs(state._index_valid, True)
                x = self.randn(device, 8, 32)
                model(x[:2], state)
                valid = state.clone()
                model(x[2:4], state, fast_path=True, positions=[2, 3])
                self.assertIs(state._index_valid, False)
                copied = valid.clone()
                copied.copy_from(state)
                for slot in (state, state.clone(), copied):
                    self.assert_live(slot, state)
                    for options in ({}, {"fast_path": False}, {"return_intermediates": True},
                                    {"fast_path": True, "return_intermediates": True}):
                        with self.assertRaisesRegex(ValueError, "fast_path.*reset"):
                            model(x[4:5], slot, **options)
                        self.assert_live(slot, state)
                    with self.assertRaises(ValueError):
                        model(x[4:5], slot, fast_path=True, positions=[3])
                    self.assert_live(slot, state)
                copied.copy_from(valid)
                self.assert_live(copied, valid)
                model(x[2:4], copied)
                state.reset()
                self.assertEqual(state.seq_len, 0)
                self.assertIs(state._index_valid, True)
                fresh = QSAState.zeros(model.cfg, device)
                exact(model(x, state), model(x, fresh))
                self.assert_live(state, fresh)
                with self.assertRaisesRegex(ValueError, "max_seq_len"):
                    model(x[:1], state, fast_path=True)
                self.assert_live(state, fresh)

    def test_projection_failure_and_retry(self):
        for device in DEVICES:
            for length, prefix_fast, append_fast in (
                    (8, False, True), (8, True, True), (19, True, True), (19, True, False)):
                with self.subTest(device=device, length=length, prefix_fast=prefix_fast,
                                  append_fast=append_fast):
                    model = self.model(device, length)
                    x = self.randn(device, 6, 32)
                    state = QSAState.zeros(model.cfg, device)
                    model(x[:3], state, fast_path=prefix_fast)
                    before = state.clone()
                    for name in ("proj_k", "proj_v", "proj_o"):
                        linear = getattr(model, name)
                        malformed = partial(F.linear, weight=linear.keywords["weight"][:-1])
                        broken = replace(model, **{name: malformed})
                        with self.assertRaisesRegex(ValueError, "Expected projection"):
                            broken(x[3:], state, fast_path=append_fast)
                        self.assert_live(state, before)
                    expected = model(x[3:], before, fast_path=append_fast)
                    exact(model(x[3:], state, fast_path=append_fast), expected)
                    self.assert_live(state, before)

    def test_packed_batch_limit(self):
        resident = test_q4_qsa.ResidentTests().resident(grouped=True)
        for invalid in (0, -1, True, 1.5, None, "4"):
            with self.subTest(max_batch=invalid):
                resident.bank.max_batch = invalid
                with self.assertRaisesRegex(ValueError, "max_batch"):
                    Qwen4QSA.from_resident(resident)
        resident.bank.max_batch = 3
        model = Qwen4QSA.from_resident(resident, max_seq_len=7)
        x = self.randn("cpu", 7, 2048)
        model(x, QSAState.zeros(model.cfg, "cpu"), fast_path=True)
        self.assertEqual([size for _, size in resident.rows], [3, 3, 1, 3, 3, 1])
        for device in DEVICES:
            x = self.randn(device, 7, 32)
            linear = self.linear(device, 32, 16)
            for limit in (1, 3, 7, 128):
                expected = torch.cat([linear(chunk) for chunk in x.split(limit)])
                exact(_packed_linear(linear, x, max_batch=limit), expected)


class PLETests(LayerTests):
    def model(self, device):
        cfg = PLEConfig(3, 2, 4, 99, 8, 2, 32, (7, 11, 13),
                        (0, 7, 18, 31), (7, 11, 13, 17))
        table = self.randn(device, 48, cfg.head_dim)

        def lookup(rows):
            return table[rows].reshape(-1, cfg.hidden_size)

        d, c = cfg.hidden_size, cfg.hc_dim
        return Qwen4PLE(cfg, lookup, self.linear(device, d, c), self.linear(device, d, d),
                        *[self.randn(device, c).abs() for _ in range(3)],
                        self.randn(device, c, cfg.conv_kernel))

    def assert_bits(self, actual, expected):
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.shape, expected.shape)
        exact(actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32))

    def assert_state(self, actual, expected):
        self.assertEqual(actual.prev_tokens, expected.prev_tokens)
        self.assert_bits(actual.conv_state, expected.conv_state)

    def test_bitwise_parity_and_history(self):
        for device in DEVICES:
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                with self.subTest(device=device, dtype=dtype):
                    model = self.model(device)
                    tokens = [1, 2, 99, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
                    hidden = self.randn(device, len(tokens), 2, 32).to(dtype)
                    states = [PLEState.zeros(model.cfg, device) for _ in range(3)]
                    for start, end in ((0, 2), (2, 3), (3, 13), (13, 14)):
                        args = tokens[start:end], hidden[start:end]
                        trace = end != 3
                        expected = model(*args, states[0], return_intermediates=trace)
                        self.assertEqual(states[0].prev_tokens, tuple(tokens[end - 2:end]))
                        for slot, check in zip(states[1:], (True, False)):
                            actual = model(*args, slot, check_finite=check, return_intermediates=trace)
                            if trace:
                                self.assert_bits(actual[0], expected[0])
                                self.assertEqual(actual[1].keys(), expected[1].keys())
                                for name in expected[1]:
                                    self.assert_bits(actual[1][name], expected[1][name])
                            else:
                                self.assert_bits(actual, expected)
                            self.assert_state(slot, states[0])

    def test_nonfinite_checks_and_atomicity(self):
        for device in DEVICES:
            model = self.model(device)
            hidden = self.randn(device, 3, 2, 32)
            state = PLEState.zeros(model.cfg, device)
            model([1, 2], hidden[:2], state)
            for value in (float("nan"), float("inf"), -float("inf")):
                for source in ("hidden", "conv_state"):
                    with self.subTest(device=device, source=source, value=value):
                        slot = state.clone()
                        x = hidden[2:].clone()
                        target = x if source == "hidden" else slot.conv_state
                        target.flatten()[0] = value
                        before = slot.clone()
                        for options in ({}, {"check_finite": True}):
                            with self.assertRaisesRegex(ValueError, "Non-finite PLE"):
                                model([3], x, slot, **options)
                            self.assert_state(slot, before)
                        model([3], x, slot, check_finite=False)
                        self.assertEqual(slot.prev_tokens, (2, 3))

    def test_validation_in_both_modes(self):
        for device in DEVICES:
            model = self.model(device)
            x = self.randn(device, 1, 2, 32)
            state = PLEState.zeros(model.cfg, device)
            model([1], x, state)
            for check in (True, False):
                with self.subTest(device=device, check=check):
                    for tokens, hidden in (([], x[:0]), ([-1], x), ([True], x),
                                           ([2**31], x), (torch.tensor([1.]), x),
                                           ([1, 2], x), ([1], x.long()), ([1], x[:, :1]),
                                           ([1], x.to("meta"))):
                        before = state.clone()
                        with self.assertRaises(ValueError):
                            model(tokens, hidden, state, check_finite=check)
                        self.assert_state(state, before)
                    for bad in (replace(state, prev_tokens=(1, 2, 3)),
                                replace(state, conv_state=state.conv_state[:, :-1]),
                                replace(state, conv_state=state.conv_state.to("meta")),
                                replace(state, conv_state=state.conv_state.half())):
                        before = bad.clone()
                        with self.assertRaises(ValueError):
                            model([2], x, bad, check_finite=check)
                        self.assertEqual(bad.prev_tokens, before.prev_tokens)
                        if bad.conv_state.device.type != "meta":
                            exact(bad.conv_state, before.conv_state)
                    lookup = model.lookup_fn
                    for invalid_lookup in (lambda rows: lookup(rows).half(),
                                           lambda rows: lookup(rows)[:, :16]):
                        model.lookup_fn = invalid_lookup
                        before = state.clone()
                        with self.assertRaisesRegex(ValueError, "PLE embeddings"):
                            model([2], x, state, check_finite=check)
                        self.assert_state(state, before)
                    model.lookup_fn = lookup
                    for name in ("proj_key", "proj_value"):
                        original = getattr(model, name)
                        setattr(model, name, partial(F.linear, weight=original.keywords["weight"][:-1]))
                        before = state.clone()
                        with self.assertRaisesRegex(ValueError, "projection output"):
                            model([2], x, state, check_finite=check)
                        self.assert_state(state, before)
                        setattr(model, name, original)


if __name__ == "__main__":
    unittest.main()
