"""Q7 QSA state, transaction and long-context selection contracts."""

from dataclasses import replace
from functools import partial
import itertools
import math
import unittest

import torch
from torch.nn import functional as F

from nanovllm.layers.qsa import QSAConfig, QSAState, Qwen4QSA
from tests import test_q4_qsa as q4


DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    torch.testing.assert_close(a.contiguous().view(torch.uint8),
                               b.contiguous().view(torch.uint8), atol=0, rtol=0)


def fail_projection(x):
    raise RuntimeError("projection interrupted")


class Q7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.gen = torch.Generator().manual_seed(731)

    def fixture(self, length=32, device="cpu", dtype=torch.float32, **options):
        cfg = QSAConfig(hidden_size=16, num_heads=4, num_kv_heads=2, head_dim=8,
                        rotary_dim=4, indexer_head_dim=8, indexer_n_head=2,
                        max_seq_len=length, kv_dtype=dtype, **options)

        def linear(width, inputs=16):
            w = torch.randn(width, inputs, generator=self.gen) / math.sqrt(inputs)
            return partial(F.linear, weight=w.to(device))

        model = Qwen4QSA(cfg, linear(64), linear(16), linear(16), linear(16, 32),
                         linear(16), linear(8), *[torch.ones(8, device=device) for _ in range(4)])
        return model, torch.randn(length, 16, generator=self.gen).to(device)

    def live(self, a, b):
        n = b.seq_len
        self.assertEqual(a.seq_len, n)
        self.assertIs(a._index_valid, b._index_valid)
        groups, tail = divmod(n, b.cfg.compress_ratio)
        bits(a.k_cache[:n], b.k_cache[:n])
        bits(a.v_cache[:n], b.v_cache[:n])
        bits(a.indexer_k_pooled[:groups], b.indexer_k_pooled[:groups])
        if a.cfg.compact_index_raw:
            expected = b.indexer_k_raw[:tail] if b.cfg.compact_index_raw else b.indexer_k_raw[n-tail:n]
            bits(a.indexer_k_raw[:tail], expected)
        else:
            bits(a.indexer_k_raw[:n], b.indexer_k_raw[:n])

    def test_compact_chunks(self):
        self.assertIs(QSAConfig().compact_index_raw, False)
        for bad in (1, 0, None, "true"):
            with self.assertRaises(ValueError):
                QSAConfig(compact_index_raw=bad)
        for device, ratio in itertools.product(DEVICES, (4, 3)):
            base, x = self.fixture(device=device, compress_ratio=ratio, indexer_top_k=12)
            small = replace(base, cfg=replace(base.cfg, compact_index_raw=True))
            a, b = [QSAState.zeros(m.cfg, device) for m in (small, base)]
            self.assertEqual(b.indexer_k_raw.shape, (32, 8))
            self.assertEqual(a.indexer_k_raw.shape, (ratio - 1, 8))
            self.assertEqual(a.indexer_k_raw.untyped_storage().nbytes(), (ratio - 1) * 8 * 4)
            with self.assertRaises(ValueError):
                a.copy_from(b)
            for chunk in x.split([1, 1, 1, 1, 7, 6, 1, 1, 5, 8]):
                bits(small(chunk, a.clone()), base(chunk, b.clone()))
                out, trace = small(chunk, a, return_intermediates=True)
                ref, expected = base(chunk, b, return_intermediates=True)
                bits(out, ref)
                self.assertEqual(trace.keys(), expected.keys())
                for key in expected:
                    bits(trace[key], expected[key])
                self.live(a, b)
                clone = a.clone()
                copied = QSAState.zeros(a.cfg, device)
                copied.copy_from(a)
                for other in (clone, copied):
                    self.live(other, b)
                    for name in ("indexer_k_raw", "indexer_k_pooled", "k_cache", "v_cache"):
                        self.assertNotEqual(getattr(other, name).data_ptr(), getattr(a, name).data_ptr())
                a = copied if b.seq_len % 2 else clone
            a.reset()
            self.assertEqual(a.seq_len, 0)
            self.assertIs(a._index_valid, True)
            fresh = QSAState.zeros(base.cfg, device)
            bits(small(x[3:10], a), base(x[3:10], fresh))
            self.live(a, fresh)

    def test_rope(self):
        for device in DEVICES:
            model, x = self.fixture(device=device)
            pair = Qwen4QSA.build_rope_cache(model.cfg, device)
            self.assertIsInstance(pair, tuple)
            self.assertEqual(len(pair), 2)
            for i, t in enumerate(pair):
                self.assertEqual(t.shape, (32, 1, 2))
                self.assertEqual(t.dtype, torch.float32)
                self.assertEqual(t.device, torch.device(device))
                bits(t, (model._cos_cache, model._sin_cache)[i])
                for bad in (None, t[:-1], t.squeeze(1), t[..., :1], t.half(), t.to("meta")):
                    invalid = list(pair)
                    invalid[i] = bad
                    with self.assertRaises(ValueError):
                        replace(model, rope_cache=tuple(invalid))
            for bad in (list(pair), pair[:1], pair + pair):
                with self.assertRaises(ValueError):
                    replace(model, rope_cache=bad)
            shared = replace(model, rope_cache=pair)
            bits(shared(x, QSAState.zeros(model.cfg, device)),
                 model(x, QSAState.zeros(model.cfg, device)))

    def test_ten_resident_layers(self):
        resident = q4.ResidentTests().resident(False)
        pair = Qwen4QSA.build_rope_cache(QSAConfig(max_seq_len=33), "cpu")
        layers = []
        for layer in range(3, 40, 4):
            for table in (resident.dense, resident.separate):
                table.update({k.replace("blk.3.", f"blk.{layer}."): v
                              for k, v in table.items() if k.startswith("blk.3.")})
            layers.append(Qwen4QSA.from_resident(resident, layer, max_seq_len=33,
                                                compact_index_raw=True, rope_cache=pair))
        self.assertEqual(len(layers), 10)
        for m in layers:
            self.assertIs(m.cfg.compact_index_raw, True)
            self.assertEqual(m._cos_cache.data_ptr(), pair[0].data_ptr())
            self.assertEqual(m._sin_cache.data_ptr(), pair[1].data_ptr())

    def test_rollback(self):
        for compact, n, fast in itertools.product((False, True), range(12, 16), (False, True)):
            with self.subTest(compact=compact, old_len=n, fast=fast):
                m, x = self.fixture(compact_index_raw=compact, indexer_top_k=32 if fast else 8)
                state = QSAState.zeros(m.cfg, "cpu")
                m(x[:n], state, fast_path=fast)
                self.assertIs(state._index_valid, not fast)
                before = state.clone()
                snap = state.snapshot_commit()
                broken = replace(m, proj_o=fail_projection)
                for prefix in (0, 5):
                    if prefix:
                        m(x[n:n+prefix], state, fast_path=fast)
                    prior = state.clone()
                    with self.assertRaisesRegex(RuntimeError, "projection interrupted"):
                        broken(x[n+prefix:n+prefix+1], state, fast_path=fast)
                    self.live(state, prior)
                    state.restore_commit(snap)
                    self.live(state, before)
                for chunk in (x[n:n+5], x[n+5:n+6]):
                    bits(m(chunk, state, fast_path=fast), m(chunk, before, fast_path=fast))
                    self.live(state, before)

    def test_restore_index_validity(self):
        for compact in (True, False):
            m, x = self.fixture(compact_index_raw=compact)
            state = QSAState.zeros(m.cfg, "cpu")
            m(x[:7], state)
            before = state.clone()
            snap = state.snapshot_commit()
            m(x[7:12], state, fast_path=True)
            self.assertIs(state._index_valid, False)
            with self.assertRaises(ValueError):
                m(x[12:13], state)
            state.restore_commit(snap)
            self.live(state, before)
            bits(m(x[7:12], state), m(x[7:12], before))
            self.live(state, before)

    def check_rows(self, m, x, start, output, trace, dropped):
        # Independent CPU projections and complex RoPE. Index lanes 4..7
        # are unrotated, with two deliberately equal queries per token.
        end = start + len(output)
        pos = torch.arange(end)
        pools = x[:end//4*4, :8].reshape(-1, 4, 8).double().mean(1)
        queries = x[start:end, 8:].double()

        def norm(t):
            return t / (t.square().mean(-1, keepdim=True) + m.cfg.eps).sqrt()

        scores = (norm(queries) @ norm(pools).T).clamp_min(0) * (2 / math.sqrt(8))
        q, gate = m.proj_q(x[start:end]).reshape(-1, 4, 16).chunk(2, -1)
        q = q4.reference_norm_rope(q, m.attn_q_norm, pos[start:], m.cfg)
        k = q4.reference_norm_rope(m.proj_k(x[:end]).view(end, 2, 8),
                                   m.attn_k_norm, pos, m.cfg)
        v = m.proj_v(x[:end]).view(end, 2, 8)
        for i, length in enumerate(range(start + 1, end + 1)):
            count = length // 4
            order = sorted(range(count), key=lambda g: (-scores[i, g].item(), g))
            keep = order[:512]
            if length >= 2052:
                self.assertEqual(set(order[512:]), {dropped})
            actual = trace["indexer_top_k"][i]
            row = trace["indexer_score"][i]
            self.assertTrue(row[count:].isneginf().all())
            self.assertEqual(actual[row[actual].isfinite()].tolist(), keep)
            ids = [4*g+j for g in sorted(keep) for j in range(4)]
            ids.extend(range(4*count, length))
            if length >= 2052:
                gathered = m._decode_indices(trace["indexer_q"][i:i+1],
                                             trace["indexer_k"][:count],
                                             pos[length-1:length], length)
                self.assertEqual(gathered.tolist(), ids)
            mask = torch.full((end,), -torch.inf)
            mask[ids] = 0
            bits(trace["indexer_sel"][i], mask)
            keys = k[ids].double().repeat_interleave(2, dim=1)
            values = v[ids].double().repeat_interleave(2, dim=1)
            logits = (keys * q[i].double()).sum(-1) / math.sqrt(8)
            attended = (logits.softmax(0)[..., None] * values).sum(0)
            expected = m.proj_o((attended * gate[i].double().sigmoid()).reshape(1, -1).float())
            self.assertLess((output[i] - expected[0]).abs().max().item(), 1e-5)

    def test_boundary_rows(self):
        base, x = self.fixture(2056, compact_index_raw=True)
        m = replace(base, proj_index_k=lambda t: t[:, :8],
                    proj_index_q=lambda t: t[:, 8:].repeat(1, 2))
        x.zero_()
        x[:, 12] = 1
        x[:, 4] = 1
        # Keep attention inputs distinct even for tied index scores.
        x[:, 5] = (torch.arange(len(x)) // 4 + 1) / 512
        x[:, 6] = 1
        for low, chunks in [((0,), [2047, 5]), ((256,), [2046, 9]),
                            ((512,), [2048, 1, 3]), ((17, 479), [2046] + [1]*9)]:
            with self.subTest(low=low, chunks=chunks):
                data = x.clone()
                for g in low:
                    data[4*g:4*g+4, 4] = -1
                state = QSAState.zeros(m.cfg, "cpu")
                m(data[:chunks[0]], state, fast_path=True)
                for size in chunks[1:]:
                    start = state.seq_len
                    chunk = data[start:start+size]
                    prior = state.clone()
                    out, trace = m(chunk, state, return_intermediates=True)
                    self.check_rows(m, data, start, out, trace, max(low))
                    if state.seq_len >= 2052:
                        if size > 1:
                            m(chunk[:-1], prior)
                        sparse = m(chunk[-1:], prior, sparse_decode=True)
                        self.assertLess((sparse - out[-1:]).abs().max().item(), 1e-5)

    def test_sparse_decode(self):
        for device, dtype, compact in itertools.product(DEVICES, (torch.float16, torch.float32),
                                                        (False, True)):
            m, x = self.fixture(4100, device, dtype, compact_index_raw=compact)
            state = QSAState.zeros(m.cfg, device)
            m(x[:2048], state, fast_path=True)
            for end in (2052, 2055, 4096):
                with self.subTest(device=device, dtype=dtype, compact=compact, end=end):
                    for chunk in x[state.seq_len:end-1].split(128):
                        m(chunk, state)
                    state.k_cache[end-1:].fill_(torch.nan)
                    state.v_cache[end-1:].fill_(torch.nan)
                    state.indexer_k_pooled[(end-1)//4:].fill_(torch.nan)
                    raw_start = (end-1) % 4 if compact else end-1
                    state.indexer_k_raw[raw_start:].fill_(torch.nan)
                    control = state.clone()
                    token = x[end-1:end]
                    ref = m(token, control, sparse_decode=False)
                    default = m(token, state.clone())
                    self.assertLess((default - ref).abs().max().item(), 1e-5)
                    actual = m(token, state, sparse_decode=True)
                    self.assertLess((actual - ref).abs().max().item(), 1e-5)
                    self.live(state, control)
                    self.assertTrue(state.indexer_k_pooled[:end//4].isfinite().all())
                    # Check actual gather IDs separately, including the incomplete tail.
                    positions = torch.tensor([end-1], device=device)
                    q = m._norm_rope(m.proj_index_q(token).view(1, 2, 8), m.index_q_norm, positions)
                    pools = state.indexer_k_pooled[:end//4]
                    gathered = m._decode_indices(q, pools, positions, end)
                    score = (pools.double() @ q[0].double().T).clamp_min(0).sum(1).tolist()
                    best = sorted(range(len(score)), key=lambda g: (-score[g], g))[:512]
                    expected = [4*g+j for g in sorted(best) for j in range(4)]
                    expected.extend(range(end//4*4, end))
                    self.assertEqual(gathered.tolist(), expected)

    def test_invalid_snapshot(self):
        m, x = self.fixture(compact_index_raw=True)
        state = QSAState.zeros(m.cfg, "cpu")
        m(x[:7], state)
        before = state.clone()
        n, valid, tail = state.snapshot_commit()
        for bad in ((-1, valid, tail), (11, valid, tail), (n, 1, tail),
                    (n, valid, tail[:1]), (n, valid, tail.half()), (n, valid, tail.to("meta"))):
            with self.assertRaises(ValueError):
                state.restore_commit(bad)
            self.live(state, before)
