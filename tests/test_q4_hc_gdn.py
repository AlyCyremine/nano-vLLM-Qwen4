"""Offline Q4 HC and GDN checks with independent FP32 references."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.testing import assert_close

from nanovllm.layers.hyper_connection import (
    HyperConnection, hc_combine, hc_head_mix, hc_init, hc_mix,
)
from nanovllm.layers.layernorm import RMSNormGated
from nanovllm.layers.qwen4_gdn import GDNState, Qwen4GDN


def setUpModule():
    previous = torch.get_num_threads()
    unittest.addModuleCleanup(torch.set_num_threads, previous)
    torch.set_num_threads(1)


def rms(x, weight, eps):
    return x * weight / (x.square().mean(-1, keepdim=True) + eps).sqrt()


class HyperConnectionTests(unittest.TestCase):
    def test_streams_and_projections(self):
        gen = torch.Generator().manual_seed(14)
        embed = torch.randn(5, 7, generator=gen).bfloat16()
        streams = hc_init(embed)
        self.assertEqual(streams.shape, (5, 4, 7))
        for stream in streams.unbind(1):
            assert_close(stream, embed.float(), rtol=0, atol=0)
        residual = streams * torch.tensor([0.01, -1, 3, 20])[None, :, None]
        weight = torch.randn(4, 7, generator=gen)
        down = torch.randn(7, 28, generator=gen)
        up = torch.randn(28, 3, generator=gen)
        eps = 1e-4
        xn = rms(residual, weight, eps)
        lo = xn.flatten(1) @ down[:3].T / 4
        inject = xn.flatten(1) @ down[3:].T / 4
        gate = (lo * lo.sigmoid() @ up.T).reshape_as(xn)
        expected = (xn * gate.sigmoid()).sum(1) / 4

        def project(matrix):
            def linear(x):
                self.assertEqual(len(x), len(residual))
                return x @ matrix.T
            return linear

        for length in (5, 1):
            residual = streams[:length] * torch.tensor([0.01, -1, 3, 20])[None, :, None]
            mixed, logits = hc_mix(residual, weight.flatten(), project(down), project(up), eps=eps)
            assert_close(mixed, expected[:length])
            assert_close(logits, inject[:length])
            separate = HyperConnection(weight, proj_down=project(down[:3]),
                                       proj_inject=project(down[3:]), proj_up=project(up), eps=eps)
            assert_close(separate(residual), (expected[:length], inject[:length]))
            assert_close(hc_head_mix(residual, weight, project(down[:3]), project(up), eps=eps),
                         expected[:length])
            block = embed[:length].float()
            scatter = residual + block[:, None, :] * (2 * inject[:length].sigmoid())[:, :, None]
            assert_close(hc_combine(residual, block, logits), scatter)
            assert_close(hc_combine(residual, block, torch.zeros_like(logits)),
                         residual + block[:, None, :], rtol=0, atol=0)

    def test_invalid_inputs(self):
        x = torch.ones(2, 4, 3)
        w = torch.ones(4, 3)
        down = nn.Linear(12, 6)
        up = nn.Linear(2, 12)
        for args in ((x[:, :1], w, down, up), (x, w.T, down, up),
                     (x, w, nn.Linear(12, 4), up), (x, w, down, nn.Linear(2, 11)),
                     (x, w, lambda t: down(t)[:1], up)):
            with self.assertRaises(ValueError):
                hc_mix(*args)
        with self.assertRaises(ValueError):
            hc_init(x[:, 0], True)
        with self.assertRaises(ValueError):
            hc_combine(x, x[:, 0], torch.ones(2, 3))
        with self.assertRaises(ValueError):
            HyperConnection(w, down, up, proj_inject=down)
        with self.assertRaises(ValueError):
            hc_mix(x, w, down, up, eps=math.nan)


class GDNTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(42)

        def sample(*shape):
            return torch.randn(*shape, generator=gen)

        self.x = sample(130, 9).bfloat16()
        self.qkvz = sample(192, 9) / 4
        self.ba = sample(64, 9) / 4
        self.out = sample(9, 64) / 8
        self.params = dict(
            conv_weight=sample(128, 4) / 2, dt_bias=sample(32),
            ssm_a=-sample(32).abs() - 0.1, ssm_norm_weight=sample(2),
            proj_qkvz=self.linear(self.qkvz), proj_beta_alpha=self.linear(self.ba),
            proj_out=self.linear(self.out),
        )
        self.layer = Qwen4GDN(**self.params)
        self.initial = GDNState(sample(128, 3), sample(32, 2, 2))

    @staticmethod
    def linear(weight):
        # Fixed reduction order makes the raw QKV history bitwise comparable.
        return lambda x: (x[:, None, :] * weight).sum(-1)

    def reference(self, x, *, silu=False):
        p = self.params
        qkv, z = (x.float() @ self.qkvz.T).split((128, 64), dim=1)
        beta, alpha = (x.float() @ self.ba.T).chunk(2, dim=1)
        decay = torch.exp(p["ssm_a"] * torch.log1p(torch.exp(alpha + p["dt_bias"])))
        window = torch.cat((self.initial.conv_state, qkv.T), dim=1)
        conv = torch.nn.functional.conv1d(
            window[None], p["conv_weight"][:, None], groups=128
        )[0].T
        q, k, v = (conv * conv.sigmoid()).split((32, 32, 64), dim=1)
        indices = torch.arange(32) % 16

        def normalize(t):
            t = t.reshape(-1, 16, 2)[:, indices]
            return t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt()

        state = self.initial.recurrent_state.clone()
        outputs = []
        for qt, kt, vt, dt, bt in zip(normalize(q), normalize(k), v.reshape(-1, 32, 2),
                                       decay, beta.sigmoid()):
            state = state * dt[:, None, None]
            error = vt - (kt[:, None] @ state).squeeze(1)
            state = state + kt[:, :, None] @ (error * bt[:, None])[:, None, :]
            outputs.append((qt[:, None] @ state).squeeze(1) / math.sqrt(2))
        core = rms(torch.stack(outputs), p["ssm_norm_weight"], 1e-6).flatten(1)
        gate = z * z.sigmoid() if silu else z.sigmoid()
        return (core * gate) @ self.out.T, GDNState(window[:, -3:], state)

    def test_reference_and_gates(self):
        x = self.x[:7]
        for activation in ("sigmoid", "silu"):
            layer = Qwen4GDN(**self.params, output_gate_type=activation)
            state = self.initial.clone()
            result = layer(x, state)
            expected, final = self.reference(x, silu=activation == "silu")
            assert_close(result, expected, atol=2e-6, rtol=1e-5)
            assert_close(state.recurrent_state, final.recurrent_state, atol=2e-6, rtol=1e-5)
            assert_close(state.conv_state, final.conv_state)
            if activation == "silu":
                self.assertFalse(torch.allclose(result, self.reference(x)[0]))
        self.assertEqual(self.layer.norm.activation, "sigmoid")
        self.assertEqual(RMSNormGated(2).activation, "silu")
        for invalid in ("relu", "Sigmoid", None):
            with self.assertRaises(ValueError):
                Qwen4GDN(**self.params, output_gate_type=invalid)
            with self.assertRaises(ValueError):
                RMSNormGated(2, activation=invalid)

    def test_split_and_small_heads(self):
        params = dict(self.params)
        del params["proj_qkvz"], params["proj_beta_alpha"]
        layer = Qwen4GDN(**params, proj_qkv=self.linear(self.qkvz[:128]),
                         proj_z=self.linear(self.qkvz[128:]), proj_beta=self.linear(self.ba[:32]),
                         proj_alpha=self.linear(self.ba[32:]))
        expected = self.layer(self.x[:5], self.initial.clone())
        assert_close(layer(self.x[:5], self.initial.clone()), expected)
        conv = torch.arange(128, dtype=torch.float32).reshape(1, -1) * 1e-5
        q, k, v = layer._heads(conv)
        for actual, offset, scale in ((q, 0, math.sqrt(2)), (k, 32, 1)):
            raw = conv[:, offset:offset + 32].view(1, 16, 2)
            expected = raw / (raw.square().sum(-1, keepdim=True) + 1e-6).sqrt() / scale
            assert_close(actual, torch.cat((expected, expected), dim=1))
        assert_close(v, conv[:, 64:].view(1, 32, 2))

    def check_state(self, state, expected):
        assert_close(state.conv_state, expected.conv_state, rtol=0, atol=0)
        assert_close(state.recurrent_state, expected.recurrent_state, atol=2e-6, rtol=1e-5)

    def test_chunk_and_decode_matrix(self):
        # FP32 comparison across reduction orders, docs/09-engine-validation.md.
        tolerance = dict(atol=1e-5, rtol=1e-4)
        raw = self.linear(self.qkvz)(self.x.float())[:, :128]
        history = torch.cat((self.initial.conv_state, raw.T), dim=1)
        for length in (1, 63, 64, 65, 127, 128, 129):
            with self.subTest(length=length):
                x = self.x[:length + 1]
                full = self.initial.clone()
                expected = self.layer(x, full, mode="recurrent")
                prefix = self.initial.clone()
                self.layer(x[:-1], prefix, mode="recurrent")
                for mode, sizes in (("chunk", [length]), ("auto", [2, 1, 17, 3, 41, 5, 60]),
                                    ("auto", [1] * length)):
                    with self.subTest(mode=mode, parts=len(sizes)):
                        state = self.initial.clone()
                        start = 0
                        for size in sizes:
                            end = min(length, start + size)
                            output = self.layer(x[start:end], state, mode=mode)
                            assert_close(output, expected[start:end], **tolerance)
                            assert_close(state.conv_state, history[:, end:end + 3], rtol=0, atol=0)
                            start = end
                            if end == length:
                                break
                        self.assertEqual(start, length)
                        self.check_state(state, prefix)
                        decode = self.layer(x[length:], state)
                        assert_close(decode, expected[length:], **tolerance)
                        self.check_state(state, full)
                        assert_close(state.conv_state, history[:, length + 1:length + 4],
                                     rtol=0, atol=0)

    def test_state_lifecycle(self):
        state = self.layer.new_state()
        self.assertEqual(state.conv_state.shape, (128, 3))
        self.assertEqual(state.recurrent_state.shape, (32, 2, 2))
        state.copy_from(self.initial)
        snapshot = state.clone()
        state.reset()
        self.check_state(state, self.layer.new_state())
        self.check_state(snapshot, self.initial)
        state.copy_from(snapshot)
        snapshot.reset()
        self.check_state(state, self.initial)
        for bad in (GDNState.zeros(128, 4, 32, 2, 3),
                    GDNState(self.initial.conv_state, self.initial.recurrent_state.bfloat16())):
            with self.assertRaises(ValueError):
                state.copy_from(bad)
            self.check_state(state, self.initial)
        pool = torch.arange(24, dtype=torch.float32)
        dst = GDNState(pool[:12].view(4, 3), pool[12:].view(3, 2, 2))
        src = GDNState(pool[12:].view(4, 3), pool[:12].view(3, 2, 2))
        expected = src.clone()
        dst.copy_from(src)
        self.check_state(dst, expected)
        with self.assertRaises(ValueError):
            GDNState(dst.conv_state, src.recurrent_state).reset()
        self.check_state(dst, expected)

    def test_failure_is_atomic(self):
        x = self.x[:3]
        state = self.initial.clone()

        def unchanged():
            assert_close(state.conv_state, self.initial.conv_state, rtol=0, atol=0)
            assert_close(state.recurrent_state, self.initial.recurrent_state, rtol=0, atol=0)

        for bad in (x[:0], x[0], x.long(), x[:, :-1]):
            with self.assertRaises((ValueError, RuntimeError)):
                self.layer(bad, state)
            unchanged()
        for options in (dict(mode="bad"), dict(chunk_size=0), dict(chunk_size=True)):
            with self.assertRaises(ValueError):
                self.layer(x, state, **options)
            unchanged()
        for name in ("proj_qkvz", "proj_beta_alpha", "proj_out"):
            layer = Qwen4GDN(**{**self.params, name: lambda t: t[:, :1]})
            with self.assertRaises(ValueError):
                layer(x, state)
            unchanged()

        def fail(_):
            raise RuntimeError("projection failed")

        layer = Qwen4GDN(**{**self.params, "proj_out": fail})
        with self.assertRaisesRegex(RuntimeError, "projection failed"):
            layer(x, state)
        unchanged()
        bad = GDNState(state.conv_state, state.recurrent_state.transpose(1, 2))
        with self.assertRaises(ValueError):
            self.layer(x, bad)
        unchanged()

    def test_resident_decode(self):
        prefix = "blk.0."
        dense = {
            prefix + "ssm_conv1d.weight": self.params["conv_weight"],
            prefix + "ssm_dt.bias": self.params["dt_bias"],
            prefix + "ssm_a": self.params["ssm_a"],
            prefix + "ssm_norm.weight": self.params["ssm_norm_weight"],
            prefix + "ssm_beta_alpha.weight": self.ba,
        }
        weights = {prefix + "attn_qkv_gate.weight": self.qkvz,
                   prefix + "ssm_out.weight": self.out}
        rows = {name: [] for name in weights}

        def bank_linear(name, x):
            rows[name].append(len(x))
            return x @ weights[name].T

        bank = SimpleNamespace(linear=bank_linear)
        layer = Qwen4GDN.from_resident(SimpleNamespace(dense=dense, bank=bank), 0)
        for length, parts in ((1, [1]), (128, [128]), (129, [128, 1])):
            with self.subTest(length=length):
                for calls in rows.values():
                    calls.clear()
                state = self.initial.clone()
                x = self.x[:length]
                with patch("torch.nn.functional.linear", wraps=nn.functional.linear) as linear:
                    result = layer(x, state)
                self.assertEqual(rows[prefix + "attn_qkv_gate.weight"], parts)
                self.assertEqual(rows[prefix + "ssm_out.weight"], parts)
                linear.assert_called_once()
                self.assertEqual(len(linear.call_args.args[0]), length)
                assert_close(linear.call_args.args[1], self.ba)
                expected, final = self.reference(x)
                tolerance = dict(atol=2e-6, rtol=1e-5) if length == 1 else dict(atol=1e-5, rtol=1e-4)
                assert_close(result, expected, **tolerance)
                assert_close(state.recurrent_state, final.recurrent_state, atol=2e-6, rtol=1e-5)
                assert_close(state.conv_state, final.conv_state)


if __name__ == "__main__":
    unittest.main()
