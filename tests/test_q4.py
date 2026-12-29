"""Q4 integration checks. Q4_MODEL_DIR enables native CPU expert handle checks."""
from concurrent.futures import CancelledError
from functools import partial
import json
import os
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen4_q4 as trial
from nanovllm.layers.hyper_connection import HyperConnection, hc_combine, hc_init
from nanovllm.layers.ple import PLEConfig, Qwen4PLE
from nanovllm.layers.qsa import QSAConfig, Qwen4QSA
from nanovllm.layers.qwen4_gdn import Qwen4GDN
from nanovllm.layers.qwen4_moe import route
from nanovllm.models.qwen4_unit import Qwen4Block, Qwen4FourLayerUnit
from nanovllm.weights.grouped import GroupedBackend
from nanovllm.weights.manifest import WeightStore


def setUpModule():
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


def make_unit():
    rng = torch.Generator().manual_seed(43)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    def linear(n, m):
        return partial(F.linear, weight=rand(m, n) / n**0.5)

    def hc():
        return HyperConnection(torch.ones(4, 32), linear(128, 12), linear(8, 128))

    def gdn():
        return Qwen4GDN(conv_weight=rand(32, 4) / 2, dt_bias=rand(4),
                        ssm_a=-rand(4).abs(), ssm_norm_weight=torch.ones(4),
                        proj_qkvz=linear(32, 48), proj_beta_alpha=linear(32, 8),
                        proj_out=linear(16, 32))

    def moe():
        # The native MoE requires width 2048. Use real Top-8 routing and
        # small gated experts with a shared branch at width 32.
        router = rand(8, 32)
        gate, up, down = (rand(8, 32, 32) / 32**0.5 for _ in range(3))
        shared = linear(32, 32)

        def forward(x, cancel=None):
            _, ids, prob = route(x, router)
            hidden = F.silu(x @ gate) * (x @ up)
            outputs = (hidden @ down).transpose(0, 1)
            chosen = outputs.gather(1, ids.long().unsqueeze(-1).expand(-1, -1, 32))
            return shared(x) + (chosen * prob.unsqueeze(-1)).sum(1), {"bytes": 32 * len(x)}

        return forward

    table = rand(16 * 31, 2)
    cfg = PLEConfig(3, 8, 4, 248044, 2, 4, 32, (13, 29, 47),
                    tuple(range(0, 16 * 31, 31)), (31,) * 16)
    ple = Qwen4PLE(cfg, lambda rows: table[rows].reshape(-1, 32),
                   linear(32, 128), linear(32, 32), *[torch.ones(128) for _ in range(3)],
                   rand(128, 4) / 2)
    qcfg = QSAConfig(hidden_size=32, num_heads=4, num_kv_heads=2, head_dim=16,
                     rotary_dim=8, indexer_head_dim=16, indexer_n_head=2,
                     indexer_top_k=8, max_seq_len=257, kv_dtype=torch.float32)
    qsa = Qwen4QSA(qcfg, linear(32, 128), linear(32, 32), linear(32, 32),
                   linear(64, 32), linear(32, 32), linear(32, 16),
                   *[torch.ones(16) for _ in range(4)])
    blocks = [Qwen4Block(hc(), mixer, hc(), moe(), ple if i == 1 else None)
              for i, mixer in enumerate((gdn(), gdn(), gdn(), qsa))]
    embeddings = rand(257, 32)
    return Qwen4FourLayerUnit(lambda ids: embeddings[ids % 257], 4, blocks)


class FourLayers(unittest.TestCase):
    def setUp(self):
        self.unit = make_unit()
        self.addCleanup(self.unit.close)
        self.ids = [(i * 37) % 251 for i in range(257)]
        self.ids[12:15] = [248046, 248044, 248044]

    def check_state(self, actual, expected, exact=False):
        a, b = trial.snapshot(actual), trial.snapshot(expected)
        self.assertEqual(a[:3], b[:3])
        self.assertEqual(len(a[3]), 11)
        for x, y in zip(a[3], b[3]):
            if exact:
                torch.testing.assert_close(x, y, atol=0, rtol=0)
            else:
                torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-4)

    def test_topology_and_nodes(self):
        ids = torch.tensor(self.ids[:33])
        out, nodes = self.unit.forward(ids, self.unit.new_state(), record_nodes=True)
        self.assertEqual(out.shape, (33, 4, 32))
        self.assertEqual(len(nodes), 25)
        hidden = hc_init(self.unit.embed_fn(ids), 4)
        state = self.unit.new_state()
        for i, block in enumerate(self.unit.blocks):
            if i == 1:
                hidden = block.ple.forward(ids, hidden, state.ple)
            x, inject = block.hc_attn.mix(hidden)
            if i < 2:
                torch.testing.assert_close(nodes[f"hc_mixed-{i}-attn"], x)
            if i < 3:
                y = block.mixer.forward(x, state.gdn[i], mode="recurrent")
            else:
                y = block.mixer.forward(x, state.qsa)
            hidden = hc_combine(hidden, y, inject)
            x, inject = block.hc_ffn.mix(hidden)
            y, _ = block.moe(x.contiguous())
            if i < 2:
                torch.testing.assert_close(nodes[f"hc_mixed-{i}-ffn"], x)
                torch.testing.assert_close(nodes[f"ffn_out-{i}"], y)
            hidden = hc_combine(hidden, y, inject)
            torch.testing.assert_close(nodes[f"l_last-{i}"], hidden)
        torch.testing.assert_close(out, hidden)

    def test_split_decode_and_full_capacity(self):
        for mode in ("recurrent", "auto"):
            with self.subTest(mode=mode):
                self.check_splits(mode)

    def check_splits(self, mode):
        for length, splits in ((128, [13, 1, 6, 43, 65]), (257, [128, 128, 1])):
            with self.subTest(length=length):
                ids = self.ids[:length]
                expected = self.unit.new_state()
                whole = torch.cat([self.unit.forward(ids[i:i+128], expected, gdn_mode=mode)
                                   for i in range(0, length, 128)])
                for sizes in (splits, [1] * length):
                    with self.subTest(steps=len(sizes)):
                        self.check_partition(ids, sizes, whole, expected, mode)

    def check_partition(self, ids, sizes, whole, expected, mode):
        state = self.unit.new_state()
        parts = []
        for size in sizes:
            offset = state.seq_len
            parts.append(self.unit.forward(ids[offset:offset + size], state, gdn_mode=mode))
        self.check_state(state, expected)
        if len(ids) == 128:
            ref = self.unit.forward([11], expected.clone())
            torch.testing.assert_close(self.unit.forward([11], state), ref)
        else:
            before = state.clone()
            with self.assertRaises(ValueError):
                self.unit.forward([11], state)
            self.check_state(state, before, exact=True)
        # FP32 triangular solves and serial updates round differently. The
        # four-layer output accumulates these differences through the gates.
        atol = 5e-5 if mode == "auto" else 1e-5
        torch.testing.assert_close(torch.cat(parts), whole, atol=atol, rtol=1e-4)

    def test_record_and_replay_fixed_routes(self):
        rng = torch.Generator().manual_seed(91)
        resident = SimpleNamespace(dense={}, bank=SimpleNamespace(
            linear=lambda name, x, up, down: F.silu(x) * x))

        def experts(x, ids, prob, cancel):
            # Distinct expert scales make the result depend on both IDs and weights.
            scale = ((ids.float() + 1) * prob).sum(1, keepdim=True) / 16
            return x * scale, {"bytes": x.numel() * x.element_size()}

        for i, block in enumerate(self.unit.blocks):
            resident.dense[f"blk.{i}.ffn_gate_inp_shexp.weight"] = torch.ones(32)
            block.moe = SimpleNamespace(resident=resident, layer=i, experts=experts,
                                        router=torch.randn(16, 32, generator=rng))
        ids = self.ids[:33]
        state = self.unit.new_state()
        out, nodes, stats, routes = self.unit.forward(
            ids, state, record_routes=True, record_nodes=True, profile=True)
        self.assertEqual(len(stats["moe_stats"]), 4)
        self.assertEqual(routes.keys(), {0, 1, 2, 3})
        for i, (indices, prob) in routes.items():
            self.assertEqual(indices.shape, (33, 8))
            self.assertEqual(indices.dtype, torch.int32)
            self.assertEqual(prob.dtype, torch.float32)
            weights, expected = nodes[f"router_logits-{i}"].softmax(1).topk(8)
            self.assertTrue(torch.equal(indices, expected.int()))
            torch.testing.assert_close(prob, weights / weights.sum(1, keepdim=True))
            # Changing the router must affect free routing only.
            self.unit.blocks[i].moe.router.neg_()
        free, _ = self.unit.forward(ids, self.unit.new_state(), record_routes=True)
        self.assertFalse(torch.allclose(free, out))
        replay = self.unit.new_state()
        fixed, fixed_nodes, recorded = self.unit.forward(
            ids, replay, fixed_routes=routes, record_routes=True, record_nodes=True)
        torch.testing.assert_close(fixed, out, atol=0, rtol=0)
        self.check_state(replay, state, exact=True)
        self.assertEqual(recorded.keys(), routes.keys())
        for i in routes:
            self.assertNotIn(f"router_logits-{i}", fixed_nodes)
            torch.testing.assert_close(recorded[i], routes[i], atol=0, rtol=0)
        split = self.unit.new_state()
        parts = []
        for start, end in ((0, 13), (13, 20), (20, 33)):
            selection = {i: (idx[start:end], p[start:end]) for i, (idx, p) in routes.items()}
            parts.append(self.unit.forward(ids[start:end], split, fixed_routes=selection))
        torch.testing.assert_close(torch.cat(parts), out, atol=1e-5, rtol=1e-4)
        self.check_state(split, state)
        before = replay.clone()
        for invalid in ({0: routes[0]}, {**routes, 3: (routes[3][0], routes[3][1] * 2)}):
            with self.assertRaises(ValueError):
                self.unit.forward(ids, replay, fixed_routes=invalid)
            self.check_state(replay, before, exact=True)

    def test_ple_boundary_across_calls(self):
        def last(token, boundary):
            state = self.unit.new_state()
            self.unit.forward([token, boundary], state)
            _, nodes = self.unit.forward([9], state, record_nodes=True)
            self.assertEqual(state.ple.prev_tokens, (boundary, 9))
            return nodes["ple_embd"]

        self.assertTrue(torch.equal(last(3, 248044), last(7, 248044)))
        self.assertFalse(torch.equal(last(3, 248046), last(7, 248046)))

    def test_future_tokens_do_not_change_prefix(self):
        def trace(ids):
            return self.unit.forward(ids, self.unit.new_state(), record_nodes=True)[1]

        a = trace(self.ids[:33])
        b = trace(self.ids[:13] + self.ids[33:53])
        for key in ("l_last-0", "l_last-1", "l_last-2", "l_last-3", "attn_output-3",
                    "indexer_sel-3", "indexer_top_k-3", "indexer_score-3"):
            torch.testing.assert_close(a[key][:13], b[key][:13], atol=0, rtol=0)
        self.assertTrue(torch.isneginf(a["indexer_sel-3"][:13, 13:]).all())

    def test_abort_and_reuse(self):
        a, b = self.ids[:33], self.ids[40:61]
        state = self.unit.new_state()
        baseline = self.unit.forward(a, state)
        preserved = state.clone()
        for layer, failure in ((0, RuntimeError), (1, CancelledError),
                               (3, RuntimeError), (3, CancelledError)):
            with self.subTest(layer=layer, failure=failure):
                event = Event()
                block = self.unit.blocks[layer]
                original = block.moe

                def interrupt(x, cancel):
                    result = original(x, cancel=cancel)
                    if failure is RuntimeError:
                        raise RuntimeError("injected")
                    event.set()
                    return result

                with patch.object(block, "moe", interrupt), self.assertRaises(failure):
                    self.unit.forward(b, state, cancel=event, profile=True, record_nodes=True)
                self.check_state(state, preserved, exact=True)
                state.reset()
                torch.testing.assert_close(self.unit.forward(a, state), baseline, atol=0, rtol=0)
                self.check_state(state, preserved, exact=True)
        other = self.unit.new_state()
        self.unit.forward(b, other)
        self.check_state(state, preserved, exact=True)
        other.copy_from(state)
        self.unit.forward([3], other)
        self.check_state(state, preserved, exact=True)

    def test_invalid_input_and_pre_cancel(self):
        state = self.unit.new_state()
        self.unit.forward([1, 2], state)
        before = state.clone()
        for ids in ([], [-1], [1.0], [[1]], self.ids[:129]):
            with self.assertRaises(ValueError):
                self.unit.forward(ids, state)
            self.check_state(state, before, exact=True)
        event = Event()
        event.set()
        with self.assertRaises(CancelledError):
            self.unit.forward([3], state, cancel=event)
        self.check_state(state, before, exact=True)

    def test_profile_and_return_contract(self):
        ids = self.ids[:13]
        out = self.unit.forward(ids, self.unit.new_state())
        for record in (False, True):
            result = self.unit.forward(ids, self.unit.new_state(), record_nodes=record, profile=True)
            self.assertEqual(len(result), 2 + record)
            torch.testing.assert_close(result[0], out, atol=0, rtol=0)
            if record:
                self.assertEqual(len(result[1]), 25)
            stats = result[-1]
            self.assertEqual(len(stats["moe_stats"]), 4)
            self.assertEqual([s["bytes"] for s in stats["moe_stats"]], [416] * 4)
            self.assertTrue(all(stats[k] > 0 for k in trial.MODULES))
            self.assertLessEqual(sum(stats[k] for k in trial.MODULES), stats["total_ms"])
            self.assertEqual((stats["ple_reads"], stats["store_read_bytes"]), (0, 0))


@unittest.skipUnless(os.getenv("Q4_MODEL_DIR"), "Set Q4_MODEL_DIR for native handles")
class NativeHandles(unittest.TestCase):
    def test_partial_construction_and_close(self):
        model = Path(os.environ["Q4_MODEL_DIR"])
        dll = model.parents[2] / "runtime/b13735/win"
        synthetic = make_unit()
        self.addCleanup(synthetic.close)
        blocks = synthetic.blocks
        dense = {f"blk.{i}.hc_{kind}_norm.weight": torch.ones(128)
                 for i in range(4) for kind in ("attn", "ffn")}
        dense.update({f"blk.{i}.ffn_gate_inp.weight": torch.ones(8, 32) for i in range(4)})
        resident = SimpleNamespace(dense=dense)
        # Only substitute the GPU weight factories. ExpertLayer uses the real
        # mapped GGUF, native CPU backend and lease bookkeeping.
        with (WeightStore(model, rehash=False) as store, GroupedBackend(dll, "cpu") as cpu,
              patch.object(Qwen4PLE, "from_resident", return_value=blocks[1].ple),
              patch.object(Qwen4GDN, "from_resident", side_effect=lambda r, i: blocks[i].mixer),
              patch.object(Qwen4QSA, "from_resident", return_value=blocks[3].mixer)):
            for i in range(4):
                key = f"blk.{i}.hc_ffn_norm.weight"
                weight = dense.pop(key)
                with self.assertRaisesRegex(KeyError, key):
                    Qwen4FourLayerUnit.from_resident(store, resident, cpu)
                self.assertEqual(store.leases, 0)
                self.assertFalse(cpu.children)
                dense[key] = weight
            with Qwen4FourLayerUnit.from_resident(store, resident, cpu) as unit:
                self.assertEqual(store.leases, 4)
                self.assertEqual(len(cpu.children), 4)
                self.assertEqual([b.moe.layer for b in unit.blocks], list(range(4)))
            unit.close()
            self.assertEqual(store.leases, 0)
            self.assertFalse(cpu.children)
            with self.assertRaises(RuntimeError):
                unit.new_state()


class TrialHelpers(unittest.TestCase):
    def test_summary_uses_individual_wall_times(self):
        samples = [dict.fromkeys(trial.MODULES, 0.25) for _ in range(32)]
        for i, sample in enumerate(samples):
            sample.update(wall_ms=i + 1, ple_reads=16, read_bytes=100)
        samples[3]["wall_ms"] = 100
        result = trial.summarize(samples)
        self.assertEqual(result["median_ms"], 17.5)
        self.assertEqual(result["max_ms"], 100)
        self.assertAlmostEqual(result["p95_ms"], 31.45)
        self.assertEqual(result["ple_reads"], 512)
        self.assertEqual(result["read_bytes"], 3200)

    def test_error_rejects_nonfinite_and_broadcast(self):
        x = torch.ones(2, 3)
        with self.assertRaises(ValueError):
            trial.error(x, x[0])
        with self.assertRaises(ValueError):
            trial.error(x, x * torch.nan)
        self.assertEqual(trial.error(x, x)["rel"], 0)

    def test_validation_rejects_excess_error_and_wrong_sets(self):
        isolation = {phase: {"rel": 0.025, "cosine": 0.999} for phase in ("prefill", "decode")}
        isolation.update(fixed_route_prefill={"rel": 0.01}, fixed_route_decode={"rel": 0.01})
        nodes = {"l_last-3": {"rel": 0.05}}
        report = {"alignment": {"audit": {"phases": {"decode": nodes}}}, "isolation": isolation}
        self.assertEqual(trial.validate(report), [])
        for phase in ("prefill", "decode"):
            fixed = "fixed_route_" + phase
            for key, field, value in ((fixed, "rel", 0.01001), (phase, "rel", 0.02501),
                                      (phase, "cosine", 0.99899)):
                with self.subTest(key=key, field=field), patch.dict(isolation[key], {field: value}):
                    self.assertEqual(trial.validate(report), ["chunk/" + key])
            with patch.dict(isolation):
                del isolation[fixed]
                self.assertEqual(trial.validate(report), ["chunk/" + fixed])
        nodes.update({
            "l_last-3": {"rel": 0.051},
            "indexer_top_k-3": {"rel": 0.0, "set_agreement": 0.99},
            "indexer_sel-3": {"rel": 0.0, "mask_agreement": 0.99},
        })
        self.assertCountEqual(trial.validate(report), [
            "audit/decode/l_last-3", "audit/decode/indexer_top_k-3",
            "audit/decode/indexer_sel-3"])
        nodes["indexer_sel-3"].update(mask_agreement=1, selected_count_agreement=0.99)
        self.assertIn("audit/decode/indexer_sel-3", trial.validate(report))

    def test_padded_reference_mask(self):
        for length in (33, 128):
            with self.subTest(length=length):
                actual = torch.full((length, length), -torch.inf).triu(1)
                ref = torch.full((1, 40 if length == 33 else 128, 4096), -torch.inf)
                for row in range(length):
                    complete, tail = divmod(row + 1, 4)
                    ref[0, row, :4 * complete] = 0
                    start = (row // 8 + 1) * 8 + row % 8 * 3
                    if row >= length - length % 8:
                        start = 4 * complete
                    ref[0, row, start:start+tail] = 0
                metrics = trial.compare_node("indexer_sel-3", actual, ref, 0)
                self.assertEqual(metrics["mask_agreement"], 1)
                self.assertEqual(metrics["rel"], 0)
                decode = torch.zeros(1, length + 1)
                ref = torch.full((1, 1, 512), -torch.inf)
                ref[0, 0, :length // 4 * 4] = 0
                ref[0, 0, 256:256 + (length + 1) % 4] = 0
                metrics = trial.compare_node("indexer_sel-3", decode, ref, length)
                self.assertEqual(metrics["mask_agreement"], 1)
                ref[0, 0, 0] = -torch.inf
                invalid = trial.compare_node("indexer_sel-3", decode, ref, length)
                self.assertLess(invalid["mask_agreement"], 1)

    def test_interleaved_decode_top_k(self):
        # Both frozen decode traces contain 64 ranks grouped by lane.
        # Valid block IDs are interleaved with padding, not a rank prefix.
        ref = torch.arange(64, dtype=torch.int32).reshape(16, 4).T.reshape(1, 1, 64)
        for length in (33, 128):
            with self.subTest(length=length):
                top = torch.arange(length // 4, dtype=torch.int64).flip(0).unsqueeze(0)
                metrics = trial.compare_node("indexer_top_k-3", top, ref, length)
                self.assertEqual(metrics["set_agreement"], 1)
                self.assertEqual(metrics["rel"], 0)
                top[0, 0] = 0
                metrics = trial.compare_node("indexer_top_k-3", top, ref, length)
                self.assertEqual(metrics["set_agreement"], 0)

    def test_preflight_rejects_tampering(self):
        runs, dll = Path("runs"), Path("dll")
        bridge = b"bridge"
        inputs = json.dumps({"cases": [{"name": "case", "ids": [1], "rendered": "x"}]}).encode()
        lock = dict(accepted=trial.digest(bridge), control=trial.digest(bridge),
                    rev=trial.REV, sha256=[item[-1] for item in trial.LOCK])
        files = {runs / "q3/verification.json": json.dumps(lock).encode(),
                 dll / "q3_bridge.dll": bridge, runs / "q1/inputs/inputs.json": inputs,
                 runs / "q1/inputs/case.txt": b"x", runs / "q1/inputs/case.ids": b"1"}
        with (patch.object(trial, "INPUTS_SHA", trial.digest(inputs)),
              patch.object(Path, "read_bytes", lambda path: files[path]),
              patch.object(Path, "read_text", lambda path: files[path].decode())):
            for path, label in ((dll / "q3_bridge.dll", "bridge"),
                                (runs / "q1/inputs/inputs.json", "Frozen inputs"),
                                (runs / "q1/inputs/case.txt", "case"),
                                (runs / "q1/inputs/case.ids", "case")):
                with self.subTest(path=path), patch.dict(files, {path: b"2"}):
                    with self.assertRaisesRegex(ValueError, label):
                        trial.preflight(runs, dll)
            lock["rev"] = "wrong"
            files[runs / "q3/verification.json"] = json.dumps(lock).encode()
            with self.assertRaisesRegex(ValueError, "Model lock"):
                trial.preflight(runs, dll)


if __name__ == "__main__":
    unittest.main()
