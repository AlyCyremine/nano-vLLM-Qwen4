"""Offline CPU checks for Q4 PLE. Set Q4_MODEL_DIR to enable the pinned GGUF check."""
import math
import os
from pathlib import Path
import random
import struct
from types import SimpleNamespace
import unittest

import torch

from nanovllm.layers.ple import PLEConfig, PLEState, Qwen4PLE, compute_ple_rows
from nanovllm.weights.gguf import Tensor, parse
from nanovllm.weights.manifest import PLE, WeightStore, dequantize_q8_0


EOS = 248044
MASK = 2**64 - 1
CFG = PLEConfig(3, 2, 4, EOS, 32, 2, 128, (MASK, 2**63 + 17, 2**62 + 33),
                (0, 7, 18, 31), (7, 11, 13, 17))
MODEL = Path(os.getenv("Q4_MODEL_DIR", Path(__file__).resolve().parents[2] /
                       "models/Qwen4-35B-A3B/GSQ-RCO-IQ3_XXS-Q8_0"))


def reference_rows(tokens, cfg):
    # Evaluate each window independently, including the current EOS.
    rows = []
    for i, token in enumerate(tokens):
        prev = tokens[max(0, i - 2):i][::-1]
        prev = (prev + [EOS, EOS])[:2]
        if prev[0] == EOS:
            prev[1] = EOS
        a, b, c = (x * m % 2**64 for x, m in zip([token] + prev, cfg.multipliers))
        for h, (offset, size) in enumerate(zip(cfg.head_offsets, cfg.head_vocab_sizes)):
            mixed = a ^ b if h < cfg.heads_per_ngram else a ^ b ^ c
            rows.append(offset + mixed % size)
    return rows


def gguf(entries):
    def string(data):
        return struct.pack("<Q", len(data)) + data

    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, len(entries))
    for key, data in entries:
        header += string(key.encode()) + struct.pack("<I", 9) + data
    header += string(PLE.encode()) + struct.pack("<IQQIQ", 2, 32, 48, 8, 0)
    header += bytes(-len(header) % 32)
    return parse(header, len(header) + 48 * 34, 1)


def synthetic_store():
    arrays = []
    for name, values in (("layer_multipliers", CFG.multipliers),
                         ("head_offsets", CFG.head_offsets),
                         ("head_vocab_sizes", CFG.head_vocab_sizes), ("layers", (1,))):
        fmt = "I" if name == "layers" else "Q"
        data = struct.pack("<IQ" + fmt * len(values), 4 if fmt == "I" else 10,
                           len(values), *values)
        arrays.append(("qwen4exp.ple." + name, data))
    meta, tensors = gguf(arrays)
    meta.update({
        "qwen4exp.ple.ngram_size": 3, "qwen4exp.ple.heads_per_ngram": 2,
        "qwen4exp.ple.conv_kernel": 4, "qwen4exp.ple.eos_token_id": EOS,
        "qwen4exp.embedding_length_per_layer_input": 32,
        "qwen4exp.hyper_connection.count": 2, "qwen4exp.embedding_length": 128,
        "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
    })
    # Inject a tiny byte-backed shard. Keep real range checks, lookup and decoding.
    store = WeightStore.__new__(WeightStore)
    store.meta = meta
    store.tensors = {PLE: tensors[0]}
    store.read_bytes = store.ple_reads = 0
    blocks = [struct.pack("<e32b", 0.1, *range(i - 16, i + 16)) for i in range(48)]
    store.maps = [None, bytes(192) + b"".join(blocks)]
    return store


class MetadataTests(unittest.TestCase):
    def test_arrays_and_tokenizer_skip(self):
        # Invalid UTF-8 payloads would fail if the parser decoded tokenizer values.
        strings = struct.pack("<IQ", 8, 100000) + struct.pack("<Q2s", 2, b"\xff\xfe") * 100000
        large = struct.pack("<IQ65I", 4, 65, *range(65))
        small = struct.pack("<IQ64Q", 10, 64, *range(64))
        meta, _ = gguf([("tokenizer.ggml.tokens", strings), ("large", large), ("small", small)])
        self.assertIsNone(meta["tokenizer.ggml.tokens"])
        self.assertIsNone(meta["large"])
        self.assertEqual(meta["small"], tuple(range(64)))

    def test_bad_arrays(self):
        for code, count in [(9, 1), (13, 0), (8, MASK), (10, 64), (8, 1)]:
            with self.subTest(code=code, count=count), self.assertRaises(ValueError):
                gguf([("bad", struct.pack("<IQQ", code, count, MASK))])

    def test_config_and_ranges(self):
        store = synthetic_store()
        self.assertEqual(store.ple_config(), CFG)
        for key, value in [
            ("layers", (True,)), ("layers", (2,)), ("layer_multipliers", (1, 2)),
            ("layer_multipliers", (1, 2, MASK + 1)), ("head_offsets", (0, 6, 18, 31)),
            ("head_offsets", (7, 0, 18, 31)), ("head_offsets", (0, 7, 18, -1)),
            ("head_offsets", (0, 7, 18, 32)), ("head_offsets", (0, 7, 18, 2**31 - 17)),
            ("head_vocab_sizes", (7, 11, 13, 0)), ("head_vocab_sizes", (7, 11, 13, 17.0)),
            ("head_vocab_sizes", (7, 11, 13)), ("ngram_size", 1), ("conv_kernel", 0),
            ("heads_per_ngram", 0), ("eos_token_id", -1),
        ]:
            store = synthetic_store()
            store.meta["qwen4exp.ple." + key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                store.ple_config()
        for dims, dtype in [((32, 47), 8), ((64, 48), 8), ((32, 48, 1), 8), ((32, 48), 30)]:
            store = synthetic_store()
            store.tensors[PLE] = Tensor(PLE, dims, dtype, 0, 1)
            with self.assertRaises(ValueError):
                store.ple_config()
        del store.meta["qwen4exp.ple.layers"]
        with self.assertRaises(ValueError):
            store.ple_config()

    @unittest.skipUnless((MODEL / "verified.json").is_file(), "Pinned model unavailable")
    def test_pinned_metadata(self):
        with WeightStore(MODEL, rehash=False) as store:
            cfg = store.ple_config()
            self.assertEqual((cfg.n_heads, cfg.head_dim, cfg.hc_dim, cfg.hist, cfg.eos_token_id),
                             (16, 128, 8192, 9, EOS))
            self.assertEqual(cfg.multipliers, (23703573157769, 20109073645365, 8052911324071))
            self.assertEqual(store.tensors[PLE].dims, (128, 160003584))
            self.assertEqual(cfg.head_offsets[-1] + cfg.head_vocab_sizes[-1], 160003086)
            tokens = [1, 2, EOS, 248046, 2**31 - 1]
            self.assertEqual(compute_ple_rows(tokens, (), cfg)[0], reference_rows(tokens, cfg))
            self.assertEqual(store.ple_reads, 0)

    def test_q8_blocks_and_row_lengths(self):
        values = [-128, -127, -1, 0, 1, 127] + list(range(26))
        scales = [0.5, -2.0, 0.0, 2**-24]
        raw = bytearray(b"".join(struct.pack("<e32b", s, *values) for s in scales))
        result = dequantize_q8_0(raw, 64)
        raw[:] = bytes(len(raw))
        expected = torch.tensor([[s * v for v in values] for s in scales], dtype=torch.float32)
        torch.testing.assert_close(result, expected.reshape(2, 64), atol=0, rtol=0)
        self.assertEqual(result.device.type, "cpu")
        for width in [0, -32, 31, 33, 32.0, True]:
            with self.assertRaises(ValueError):
                dequantize_q8_0(raw, width)
        for length in [1, 33, 34, 67, 69, 102, 135, 137]:
            with self.assertRaises(ValueError):
                dequantize_q8_0(bytes(length), 64)


class HashTests(unittest.TestCase):
    def test_windows_and_cuts(self):
        tokens = [2**31 - 1, 3, EOS, 5, 248046, 7, EOS, EOS, 11, 0]
        expected = reference_rows(tokens, CFG)
        self.assertEqual(compute_ple_rows(tokens, (), CFG), (expected, (11, 0)))
        self.assertEqual(compute_ple_rows([5], (3, EOS), CFG)[0],
                         compute_ple_rows([5], (), CFG)[0])
        self.assertNotEqual(compute_ple_rows([EOS], (2, 3), CFG)[0],
                            compute_ple_rows([EOS], (), CFG)[0])
        self.assertNotEqual(compute_ple_rows([7], (5, 248046), CFG)[0],
                            compute_ple_rows([7], (), CFG)[0])
        for cut in range(len(tokens) + 1):
            left, prev = compute_ple_rows(torch.tensor(tokens[:cut], dtype=torch.int32), (), CFG)
            right, prev = compute_ple_rows(torch.tensor(tokens[cut:], dtype=torch.int64), prev, CFG)
            self.assertEqual(left + right, expected)
            self.assertEqual(prev, (11, 0))

    def test_invalid_tokens(self):
        for bad in [[-1], [2**31], [True], [1.0], torch.ones(1, 1, dtype=torch.long),
                    torch.ones(1, dtype=torch.float32)]:
            with self.assertRaises(ValueError):
                compute_ple_rows(bad, (), CFG)
        for prev in [(1, 2, 3), (-1,), (False,)]:
            with self.assertRaises(ValueError):
                compute_ple_rows([1], prev, CFG)


def resident(projection=torch.float32, convolution=torch.float32):
    gen = torch.Generator().manual_seed(42)
    d, c = CFG.hidden_size, CFG.hc_dim
    weights = {
        "key": torch.randn(c, d, generator=gen).to(projection) / 16,
        "value": torch.randn(d, d, generator=gen).to(projection) / 16,
        "conv1d": torch.randn(c, 4, generator=gen).to(convolution) / 4,
        "norm_key": torch.ones(c), "norm_query": torch.ones(c), "norm_conv": torch.ones(c),
    }
    return SimpleNamespace(dense={"blk.1.ple_" + k + ".weight": v for k, v in weights.items()})


def inputs(n):
    tokens = [EOS if i % 17 == 3 else 248046 if i % 13 == 2 else i + 1 for i in range(n)]
    return tokens, torch.randn(n, 2, 128, generator=torch.Generator().manual_seed(9))


class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.threads)

    def setUp(self):
        self.store = synthetic_store()
        self.resident = resident()
        self.model = Qwen4PLE.from_resident(self.store, self.resident, layer=1)

    def check_state(self, actual, expected, exact=False):
        self.assertEqual(actual.prev_tokens, expected.prev_tokens)
        self.assertEqual(actual.conv_state.dtype, torch.float32)
        tol = dict(atol=0, rtol=0) if exact else dict(atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(actual.conv_state, expected.conv_state, **tol)

    def test_resident_lookup_and_shapes(self):
        state = PLEState.zeros(CFG)
        tokens, hidden = inputs(5)
        _, info = self.model(tokens, hidden, state, return_intermediates=True)
        rows = reference_rows(tokens, CFG)
        scale = struct.unpack("<e", struct.pack("<e", 0.1))[0]
        expected = torch.tensor([list(range(i - 16, i + 16)) for i in rows]) * scale
        torch.testing.assert_close(info["ple_emb"], expected.reshape(5, 128), atol=0, rtol=0)
        self.assertEqual(self.store.ple_reads, len(set(rows)))
        for layer in [0, 2, True]:
            with self.assertRaises(ValueError):
                Qwen4PLE.from_resident(self.store, self.resident, layer)
        for name in ["key", "value", "conv1d", "norm_query"]:
            bad = resident()
            bad.dense["blk.1.ple_" + name + ".weight"] = torch.ones(3)
            with self.assertRaises((ValueError, RuntimeError)):
                Qwen4PLE.from_resident(self.store, bad)

    def test_signed_gate_and_dilated_history(self):
        n = 14
        tokens, hidden = inputs(n)
        hidden.zero_()
        hidden[:, 0, 0] = 1
        hidden[:, 1, 0] = -1
        hidden[0].zero_()
        hidden[1, :, 0] *= 1e-12
        key = torch.zeros(n, 2, 128)
        key[:, :, 0] = 1
        value = torch.arange(1, n * 128 + 1, dtype=torch.float32).view(n, 128) / 128
        norm = torch.ones(2, 128)
        kernel = torch.tensor([1., -2., 3., 4.]).repeat(256, 1)
        model = Qwen4PLE(CFG, lambda rows: torch.zeros(n, 128), lambda x: key.flatten(1),
                         lambda x: value, norm, norm, norm, kernel)
        state = PLEState.zeros(CFG)
        state.conv_state.copy_(torch.arange(9) / 10)
        initial = state.conv_state.T.clone()
        y, info = model(tokens, hidden, state, return_intermediates=True)
        score = 1 / (1 / 128 + CFG.eps) / math.sqrt(128)
        signed = torch.tensor([math.sqrt(score), -math.sqrt(score)]).repeat(n, 1)
        signed[0] = 0
        signed[1] = torch.tensor([0.001, -0.001])
        gate = torch.sigmoid(signed.unsqueeze(-1))
        torch.testing.assert_close(info["ple_gate"], gate, atol=1e-7, rtol=0)
        self.assertEqual(info["ple_gate"][0, 0].item(), 0.5)
        gated = gate * value[:, None]
        torch.testing.assert_close(info["ple_gated_value"], gated)
        normalized = gated / (gated.square().mean(-1, keepdim=True) + CFG.eps).sqrt()
        padded = torch.cat([initial, normalized.flatten(1)])
        conv = sum(kernel[:, k] * padded[3*k:3*k+n] for k in range(4)).view_as(hidden)
        conv = conv * torch.sigmoid(conv)
        torch.testing.assert_close(info["ple_conv_out"], conv, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(y, hidden + gated + conv, atol=1e-5, rtol=1e-4)
        self.check_state(state, PLEState(tuple(tokens[-2:]), padded[-9:].T))

    def run_chunks(self, model, tokens, hidden, sizes):
        state = PLEState.zeros(CFG)
        outputs = []
        pos = 0
        for size in sizes:
            end = pos + size
            outputs.append(model(tokens[pos:end], hidden[pos:end], state))
            pos = end
        self.assertEqual(pos, len(tokens))
        return torch.cat(outputs), state

    def test_chunk_matrix_and_causality(self):
        rng = random.Random(91)
        for n in [1, 2, 3, 4, 5, 255, 256, 257]:
            with self.subTest(n=n):
                tokens, hidden = inputs(n)
                # WeightStore permits at most 128 positions per lookup.
                blocks = [min(128, n-i) for i in range(0, n, 128)]
                expected, state = self.run_chunks(self.model, tokens, hidden, blocks)
                random_blocks = []
                remaining = n
                while remaining:
                    size = rng.randint(1, min(128, remaining))
                    random_blocks.append(size)
                    remaining -= size
                for sizes in [[1]*n, random_blocks]:
                    actual, last = self.run_chunks(self.model, tokens, hidden, sizes)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                    self.check_state(last, state)
                if n > 1:
                    cut = n // 2
                    modified = tokens[:cut] + [999] * (n-cut)
                    changed = hidden.clone()
                    changed[cut:] *= -2
                    actual, _ = self.run_chunks(self.model, modified, changed, blocks)
                    torch.testing.assert_close(actual[:cut], expected[:cut], atol=0, rtol=0)

    def test_bf16_chunk_invariance(self):
        tokens, hidden = inputs(12)
        for projection, convolution in [(torch.bfloat16, torch.float32),
                                        (torch.float32, torch.bfloat16),
                                        (torch.bfloat16, torch.bfloat16)]:
            weights = resident(projection, convolution)
            model = Qwen4PLE.from_resident(self.store, weights)
            expected, state = self.run_chunks(model, tokens, hidden, [12])
            # Preserve the exact stored coefficients and evaluate with F32 inputs.
            fp32 = SimpleNamespace(dense={k: v.float() for k, v in weights.dense.items()})
            reference = Qwen4PLE.from_resident(self.store, fp32)
            baseline, tail = self.run_chunks(reference, tokens, hidden, [12])
            with self.subTest(projection=projection, convolution=convolution, field="F32 output"):
                torch.testing.assert_close(expected, baseline, atol=1e-5, rtol=1e-4)
            with self.subTest(projection=projection, convolution=convolution, field="F32 history"):
                self.check_state(state, tail)
            for sizes in [[1]*12, [1, 4, 1, 6]]:
                actual, last = self.run_chunks(model, tokens, hidden, sizes)
                with self.subTest(projection=projection, convolution=convolution, sizes=sizes):
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                with self.subTest(projection=projection, convolution=convolution, sizes=sizes,
                                  field="history"):
                    self.check_state(last, state)

    def test_failure_atomicity_and_slot_reuse(self):
        tokens, hidden = inputs(12)
        slot = PLEState.zeros(CFG)
        first = self.model(tokens, hidden, slot)
        saved = slot.clone()
        other = PLEState.zeros(CFG)
        self.model([7, 8], hidden[:2], other)
        self.check_state(slot, saved, exact=True)
        for ids, x in [([], hidden[:0]), ([1, -1], hidden[:2]), ([1], hidden[:2]),
                       ([1], hidden[:1].long()), ([1], hidden[:1, :1])]:
            with self.assertRaises(ValueError):
                self.model(ids, x, slot)
            self.check_state(slot, saved, exact=True)
        for invalid in [slot.conv_state[:, :-1], slot.conv_state.bfloat16()]:
            bad = PLEState(slot.prev_tokens, invalid)
            before = bad.clone()
            with self.assertRaises(ValueError):
                self.model([1], hidden[:1], bad)
            self.assertEqual(bad.prev_tokens, before.prev_tokens)
            self.assertTrue(torch.equal(bad.conv_state, before.conv_state))
        # The store enforces a row limit, including repeated indices.
        count = 128 * 16 // CFG.n_heads + 1
        with self.assertRaises(ValueError):
            self.model([1]*count, hidden[:1].expand(count, -1, -1), slot)
        self.check_state(slot, saved, exact=True)
        # Truncate inside the first requested block, leaving later rows absent.
        first_row = reference_rows(list(slot.prev_tokens) + [1], CFG)[-CFG.n_heads]
        self.store.maps[1] = self.store.maps[1][:192 + first_row * 34 + 33]
        with self.assertRaises(ValueError):
            self.model([1], hidden[:1], slot)
        self.check_state(slot, saved, exact=True)
        self.store.maps = synthetic_store().maps
        slot.reset()
        self.check_state(slot, PLEState.zeros(CFG), exact=True)
        self.model([7, 8], hidden[:2], slot)
        self.check_state(slot, other, exact=True)
        slot.reset()
        torch.testing.assert_close(self.model(tokens, hidden, slot), first, atol=0, rtol=0)
        self.check_state(slot, saved, exact=True)

    def test_nonfinite_hidden_preserves_slot(self):
        for value in [float("nan"), float("inf")]:
            state = PLEState.zeros(CFG)
            tokens, hidden = inputs(3)
            self.model(tokens[:2], hidden[:2], state)
            saved = state.clone()
            hidden[2, 0, 0] = value
            with self.subTest(value=value):
                try:
                    self.model(tokens[2:], hidden[2:], state)
                except (ValueError, FloatingPointError):
                    pass
                self.check_state(state, saved, exact=True)


if __name__ == "__main__":
    unittest.main()
