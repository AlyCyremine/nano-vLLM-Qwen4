"""CPU-only QSA contract tests with an independent numerical reference."""

from dataclasses import replace
import math
import random
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from nanovllm.layers.qsa import QSAConfig, QSAState, Qwen4QSA


def reference_norm_rope(x, weight, positions, cfg):
    # Complex pairs join the two NeoX halves. Keep the unrotated suffix intact.
    x = x.double()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg.eps) * weight
    half = cfg.rotary_dim // 2
    # RoPE frequencies and angles are rounded to FP32 before the rotation.
    freq = cfg.rope_theta ** (-torch.arange(half, dtype=torch.float32) / half)
    angles = positions[:, None, None] * freq
    phase = torch.exp(1j * angles.double())
    rotated = torch.complex(x[..., :half], x[..., half:2 * half]) * phase
    return torch.cat((rotated.real, rotated.imag, x[..., 2 * half:]), dim=-1).float()


def reference(model, x):
    cfg = model.cfg
    n = len(x)
    pos = torch.arange(n)
    raw = model.proj_index_k(x)
    means = raw[:n // 4 * 4].double().reshape(-1, 4, cfg.indexer_head_dim).mean(1)
    pools = reference_norm_rope(means[:, None], model.index_k_norm, pos[3::4] - 3, cfg)[:, 0]
    iq = model.proj_index_q(x).view(n, cfg.indexer_n_head, -1)
    iq = reference_norm_rope(iq, model.index_q_norm, pos, cfg)
    score = torch.einsum("thd,bd->tbh", iq.double(), pools.double()).clamp_min(0).sum(-1)
    score /= math.sqrt(cfg.indexer_head_dim)
    mask = torch.full((n, n), -torch.inf, dtype=torch.float64)
    for t in range(n):
        visible = (t + 1) // 4
        score[t, visible:] = -torch.inf
        order = sorted(range(visible), key=lambda b: -score[t, b].item())
        for b in order[:cfg.indexer_top_k // 4]:
            mask[t, 4 * b:4 * b + 4] = 0
        mask[t, 4 * visible:t + 1] = 0

    full = model.proj_q(x).view(n, cfg.num_heads, -1)
    q, gate = full.split(cfg.head_dim, dim=-1)
    q = reference_norm_rope(q, model.attn_q_norm, pos, cfg)
    k = model.proj_k(x).view(n, cfg.num_kv_heads, -1)
    k = reference_norm_rope(k, model.attn_k_norm, pos, cfg).to(cfg.kv_dtype)
    v = model.proj_v(x).view_as(k).to(cfg.kv_dtype)
    repeat = cfg.num_heads // cfg.num_kv_heads
    keys = k.double().repeat_interleave(repeat, dim=1)
    values = v.double().repeat_interleave(repeat, dim=1)
    logits = torch.einsum("thd,shd->hts", q.double(), keys) / math.sqrt(cfg.head_dim)
    probs = (logits + mask).softmax(-1)
    attended = torch.einsum("hts,shd->thd", probs, values)
    output = model.proj_o((attended * gate.double().sigmoid()).flatten(1).float())
    return dict(indexer_k_raw=raw, indexer_k=pools, indexer_q=iq, indexer_score=score,
                indexer_sel=mask, q_qsa=q, attn_output=output), k, v


class QSATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.rng = torch.Generator().manual_seed(415)
        self.cfg = QSAConfig(hidden_size=32, num_heads=4, num_kv_heads=2, head_dim=96,
                             indexer_head_dim=80, indexer_n_head=3, indexer_top_k=8,
                             max_seq_len=257, kv_dtype=torch.float32)
        self.x = self.randn(257, 32)
        self.model = self.make_model(self.cfg)

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.rng)

    def make_model(self, cfg):
        def linear(inputs, outputs):
            weight = self.randn(outputs, inputs) / math.sqrt(inputs)
            return lambda x: F.linear(x, weight)

        def norm(width):
            return 0.25 + self.randn(width).abs()

        h, d, i = cfg.hidden_size, cfg.head_dim, cfg.indexer_head_dim
        return Qwen4QSA(cfg, linear(h, cfg.num_heads * 2 * d),
                        linear(h, cfg.num_kv_heads * d), linear(h, cfg.num_kv_heads * d),
                        linear(cfg.num_heads * d, h), linear(h, cfg.indexer_n_head * i),
                        linear(h, i), norm(d), norm(d), norm(i), norm(i))

    def state(self, model):
        return QSAState.zeros(model.cfg, "cpu")

    def assert_live(self, actual, expected):
        self.assertEqual(actual.seq_len, expected.seq_len)
        n = actual.seq_len
        for name in ("k_cache", "v_cache", "indexer_k_raw", "indexer_k_pooled"):
            end = n // 4 if name == "indexer_k_pooled" else n
            torch.testing.assert_close(getattr(actual, name)[:end], getattr(expected, name)[:end])

    def test_independent_reference(self):
        for dtype in (torch.float32, torch.float16):
            model = replace(self.model, cfg=replace(self.cfg, kv_dtype=dtype))
            for n in (1, 2, 3, 4, 5, 17, 257):
                with self.subTest(dtype=dtype, n=n):
                    state = self.state(model)
                    x = self.x[:n]
                    out, trace = model(x, state, return_intermediates=True)
                    expected, k, v = reference(model, x)
                    for name, value in expected.items():
                        torch.testing.assert_close(trace[name], value.float(),
                                                   msg=lambda msg: name + ": " + msg)
                    torch.testing.assert_close(out, expected["attn_output"])
                    torch.testing.assert_close(state.k_cache[:n], k)
                    torch.testing.assert_close(state.v_cache[:n], v)
                    self.assertEqual(trace["indexer_top_k"].shape, (n, min(n // 4, 2)))
                    for t, chosen in enumerate(trace["indexer_top_k"]):
                        live = min((t + 1) // 4, 2)
                        best = expected["indexer_score"][t].topk(live).indices
                        self.assertEqual(set(chosen[:live].tolist()), set(best.tolist()))

    def test_sparse_selection_and_tail(self):
        # Opposite signs across heads expose ReLU-before-sum. The newest block loses.
        model = replace(self.model, cfg=replace(self.cfg, indexer_top_k=4))
        pools = torch.eye(80)[:3]
        query = torch.zeros(13, 3, 80)
        query[:, :, :3] = torch.tensor([[1., 5., -2.], [-3., -9., 2.], [1., 1., -1.]])
        scores, top, mask = model._select(query, pools, torch.arange(13), 13)
        for t in range(13):
            visible = (t + 1) // 4
            expected = torch.full((3,), -torch.inf)
            expected[:visible] = torch.tensor([2., 6., 2.])[:visible] / math.sqrt(80)
            torch.testing.assert_close(scores[t], expected)
            cells = list(range(visible * 4, t + 1))
            if visible:
                winner = int(visible >= 2)
                self.assertEqual(top[t].item(), winner)
                cells = list(range(winner * 4, winner * 4 + 4)) + cells
            self.assertEqual(torch.where(mask[t] == 0)[0].tolist(), cells)
            self.assertTrue(torch.isneginf(mask[t, mask[t] != 0]).all())
        _, top, _ = model._select(torch.zeros_like(query), pools, torch.arange(13), 13)
        self.assertEqual(top[11].item(), 0)

    def test_chunking_and_decode(self):
        rng = random.Random(271)
        for n in (1, 2, 3, 4, 5, 255, 256, 257):
            with self.subTest(n=n):
                x = self.x[:n]
                whole = self.state(self.model)
                target, trace = self.model(x, whole, return_intermediates=True)
                cuts = sorted(rng.sample(range(1, n), min(n - 1, 16)))
                prefix = max(1, n // 2)
                for ends in (cuts + [n], list(range(prefix, n + 1))):
                    state = self.state(self.model)
                    outputs = []
                    for end in ends:
                        start = state.seq_len
                        out, part = self.model(x[start:end], state, positions=torch.arange(start, end),
                                               return_intermediates=True)
                        outputs.append(out)
                        self.assertEqual(state.seq_len, end)
                        torch.testing.assert_close(part["indexer_sel"],
                                                   trace["indexer_sel"][start:end, :end])
                        torch.testing.assert_close(part["indexer_score"],
                                                   trace["indexer_score"][start:end, :end // 4])
                    torch.testing.assert_close(torch.cat(outputs), target)
                    self.assert_live(state, whole)

    def test_exact_prefix_causality(self):
        for prefix in (1, 2, 3, 4, 5, 127, 255, 256):
            with self.subTest(prefix=prefix):
                x = self.x.clone()
                x[prefix:] = self.randn(257 - prefix, 32)
                a = self.model(self.x, self.state(self.model))
                b = self.model(x, self.state(self.model))
                torch.testing.assert_close(a[:prefix], b[:prefix], rtol=0, atol=0)

    def test_reset_clone_copy_and_slot_isolation(self):
        slot = self.state(self.model)
        a, b = self.x[:17], self.x[30:59]
        original = self.model(a, slot)
        saved = slot.clone()
        slot.reset()
        self.assertEqual(slot.seq_len, 0)
        torch.testing.assert_close(self.model(b, slot), self.model(b, self.state(self.model)))
        slot.reset()
        torch.testing.assert_close(self.model(a, slot), original, rtol=0, atol=0)
        self.assert_live(slot, saved)
        slot.reset()
        slot.copy_from(saved)
        more = self.x[17:23]
        torch.testing.assert_close(self.model(more, slot), self.model(more, saved))
        self.assert_live(slot, saved)
        with self.assertRaises(ValueError):
            slot.copy_from(QSAState.zeros(replace(self.cfg, max_seq_len=20), "cpu"))

    def test_overflow_invalid_input_and_failed_retry(self):
        model = replace(self.model, cfg=replace(self.cfg, max_seq_len=5))
        state = self.state(model)
        model(self.x[:3], state)
        snapshot = state.clone()
        for x, positions in ((self.x[:3], None), (self.x[:0], None), (self.x[:1, :2], None),
                             (self.x[:1].int(), None), (self.x[:2], [3, 5]),
                             (self.x[:2], [2, 3]), (self.x[:2], [3., 4.])):
            with self.assertRaises(ValueError):
                model(x, state, positions=positions)
            self.assert_live(state, snapshot)
        for name in ("proj_index_k", "proj_index_q", "proj_q", "proj_k", "proj_v", "proj_o"):
            with self.subTest(name=name):
                bad = replace(model, **{name: lambda x: x[:, :1]})
                with self.assertRaises(ValueError):
                    bad(self.x[3:5], state)
                self.assert_live(state, snapshot)

        def cancel(x):
            raise RuntimeError("cancelled")

        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            replace(model, proj_o=cancel)(self.x[3:5], state)
        self.assert_live(state, snapshot)
        result = model(self.x[3:5], state)
        torch.testing.assert_close(result, model(self.x[:5], self.state(model))[3:])
        with self.assertRaisesRegex(ValueError, "max_seq_len"):
            model(self.x[:1], state)
        self.assertEqual(state.seq_len, 5)

    def test_invalid_config(self):
        for changes in (dict(compress_ratio=1), dict(indexer_top_k=5), dict(num_kv_heads=3),
                        dict(rotary_dim=63), dict(rotary_dim=82), dict(eps=0),
                        dict(rope_theta=float("inf")), dict(max_seq_len=True),
                        dict(kv_dtype=torch.bfloat16)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.cfg, **changes)


class PackedMatrix:
    def __init__(self, n, k, linear):
        self.n, self.k = n, k
        self.linear = linear

    def __call__(self, x):
        return self.linear(x)


class ResidentTests(unittest.TestCase):
    # GGUF dimensions reversed for dense Torch matrices, layer 3.
    shapes = {"attn_k": (512, 2048), "attn_v": (512, 2048),
              "indexer.q_proj": (512, 2048), "indexer.k_proj": (128, 2048),
              "attn_q_norm": (256,), "attn_k_norm": (256,),
              "indexer.q_norm": (128,), "indexer.k_norm": (128,)}

    def resident(self, grouped):
        dense = {}
        for key, shape in self.shapes.items():
            dtype = torch.float32 if len(shape) == 1 else torch.bfloat16
            dense[f"blk.3.{key}.weight"] = torch.ones(shape, dtype=dtype)
        rows = []
        separate = {}
        bank = SimpleNamespace(ts={}) if grouped else None
        for key, n, k in (("attn_q", 8192, 2048), ("attn_output", 2048, 4096)):
            name = f"blk.3.{key}.weight"

            def linear(x, name=name, n=n, k=k):
                self.assertEqual(x.shape[1], k)
                self.assertLessEqual(len(x), 128)
                rows.append((name, len(x)))
                return x[:, :1].expand(-1, n).contiguous()

            if grouped:
                bank.ts[name] = SimpleNamespace(dims=(k, n), linear=linear)
            else:
                separate[name] = PackedMatrix(n, k, linear)
        if grouped:
            bank.linear = lambda name, x: bank.ts[name].linear(x)
        return SimpleNamespace(dense=dense, bank=bank, separate=separate, rows=rows)

    def test_resident_and_packed_row_limit(self):
        for grouped in (True, False):
            resident = self.resident(grouped)
            model = Qwen4QSA.from_resident(resident, layer=3, max_seq_len=129)
            self.assertEqual(model.cfg, QSAConfig(max_seq_len=129))
            x = torch.ones(129, 2048)
            out = model(x, QSAState.zeros(model.cfg, "cpu"))
            self.assertEqual(out.shape, x.shape)
            self.assertTrue(out.isfinite().all())
            self.assertEqual(resident.rows, [(f"blk.3.{key}.weight", size)
                                             for key in ("attn_q", "attn_output")
                                             for size in (128, 1)])

    def test_invalid_resident_parameters(self):
        resident = self.resident(False)
        for args in (dict(layer=0), dict(layer=-1), dict(layer=43), dict(layer=3.0),
                     dict(layer=True), dict(max_seq_len=0), dict(kv_dtype=torch.int8)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Qwen4QSA.from_resident(resident, **args)

    def test_missing_weights(self):
        for grouped in (True, False):
            resident = self.resident(grouped)
            packed = resident.bank.ts if grouped else resident.separate
            for weights in (resident.dense, packed):
                for key in list(weights):
                    with self.subTest(grouped=grouped, key=key):
                        saved = weights.pop(key)
                        with self.assertRaises((KeyError, ValueError)):
                            Qwen4QSA.from_resident(resident)
                        weights[key] = saved

    def test_reject_bad_dense_shapes_at_construction(self):
        resident = self.resident(False)
        for key, weight in list(resident.dense.items()):
            for axis in range(weight.ndim):
                with self.subTest(key=key, axis=axis):
                    resident.dense[key] = weight.narrow(axis, 0, weight.size(axis) - 1)
                    with self.assertRaises(ValueError):
                        Qwen4QSA.from_resident(resident)
                    resident.dense[key] = weight

    def test_reject_bad_packed_shapes_at_construction(self):
        for grouped in (True, False):
            resident = self.resident(grouped)
            packed = resident.bank.ts if grouped else resident.separate
            for key, weight in packed.items():
                for axis in (0, 1):
                    with self.subTest(grouped=grouped, key=key, axis=axis):
                        if grouped:
                            dims = list(weight.dims)
                            dims[axis] -= 1
                            packed[key] = SimpleNamespace(dims=tuple(dims), linear=weight.linear)
                        else:
                            packed[key] = PackedMatrix(weight.n, weight.k, weight.linear)
                            setattr(packed[key], ("k", "n")[axis], 1)
                        with self.assertRaises(ValueError):
                            Qwen4QSA.from_resident(resident)
                        packed[key] = weight

    def test_reject_invalid_dense_dtype_and_device(self):
        resident = self.resident(False)
        key = "blk.3.attn_k.weight"
        weight = resident.dense[key]
        for invalid in (weight.to(torch.int32), weight.to("meta")):
            with self.subTest(dtype=invalid.dtype, device=invalid.device):
                resident.dense[key] = invalid
                with self.assertRaises(ValueError):
                    Qwen4QSA.from_resident(resident)


if __name__ == "__main__":
    unittest.main()
