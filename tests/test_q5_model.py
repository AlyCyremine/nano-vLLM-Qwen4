"""Q5 offline contract tests. Q4_MODEL_DIR points to the pinned GGUF pair."""
from concurrent.futures import CancelledError
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from nanovllm.layers.hyper_connection import hc_head_mix
from nanovllm.layers.qwen4_gdn import Qwen4GDN
from nanovllm.layers.qsa import Qwen4QSA
from nanovllm.models.qwen4_moe import Qwen4TextModel
from nanovllm.models.registry import MODEL_REGISTRY, build_model
from nanovllm.qwen4_config import Qwen4Spec
from nanovllm.weights.grouped import GroupedBackend
from nanovllm.weights.manifest import WeightStore, placement
from nanovllm.weights.tokenizer import Qwen4Tokenizer, render_chat
from tests.test_q4 import make_unit


MODEL = Path(os.getenv("Q4_MODEL_DIR", ROOT.parent /
                       "models/Qwen4-35B-A3B/GSQ-RCO-IQ3_XXS-Q8_0"))
EOS = (248046, 248044)
EOG = (248063, 248064, 248065)


def setUpModule():
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


class TokenizerTests(unittest.TestCase):
    def test_stdlib_only_import(self):
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-c",
             "from nanovllm.weights.tokenizer import Qwen4Tokenizer, render_chat"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_offline_json_and_utf8(self):
        # In-memory JSON keeps the filesystem untouched. The byte IDs here
        # are deliberately different from those used by the pinned tokenizer.
        visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        hidden = iter(range(256, 512))
        vocab = {chr(i if i in visible else next(hidden)): i for i in range(256)}
        vocab.update(ab=256, abc=257, bc=258)
        markers = {"<|im_start|>": 248045, "<|im_end|>": 248046,
                   "<|endoftext|>": 248044, "<think>": 248068, "</think>": 248069}
        data = {"model": {"vocab": vocab, "merges": ["a b", ["ab", "c"], "b c"]},
                "added_tokens": [dict(content=k, id=v, special=True) for k, v in markers.items()]}
        files = {"tokenizer.json": json.dumps(data).encode(),
                 "generation_config.json": json.dumps({"eos_token_id": list(EOS)}).encode()}
        with (patch.object(Path, "is_file", lambda p: p.name in files),
              patch.object(Path, "read_bytes", lambda p: files[p.name])):
            tok = Qwen4Tokenizer.from_dir("offline")
            files["generation_config.json"] = b'{"eos_token_id":[248046]}'
            with self.assertRaisesRegex(ValueError, "EOS"):
                Qwen4Tokenizer.from_dir("offline")
        self.assertEqual(tok.encode("abcabc"), [257, 257])
        self.assertEqual(tok.encode("中\r\n🙂"), list("中\r\n🙂".encode()))
        self.assertEqual(tok.encode("".join(markers)), list(markers.values()))
        for text in ("", "中文\n\n  \t🙂", '---\n```python\nprint("中")\n```\n',
                     '```json\n{"你好": 1}\n```', render_chat("中文")):
            self.assertEqual(tok.decode(tok.encode(text)), text)
        self.assertEqual(tok.decode([248068, 257, 248069, 248046], True), "abc")
        with self.assertRaises(ValueError):
            tok.decode([999999])

    def test_chat_template(self):
        for thinking, effort, suffix in ((False, "off", "<think></think>"),
                                          (True, "high", "<think>")):
            expected = (f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
                        "<|im_start|>system\n规则<|im_end|>\n"
                        "<|im_start|>user\n中文\nabc<|im_end|>\n"
                        f"<|im_start|>assistant\n{suffix}")
            self.assertEqual(render_chat("中文\nabc", system="规则", enable_thinking=thinking),
                             expected)

    @unittest.skipUnless(os.getenv("Q4_MODEL_DIR") or MODEL.is_dir(), "No local Deployment")
    def test_six_frozen_inputs_and_reference_outputs(self):
        tok = Qwen4Tokenizer.from_dir(MODEL.parent / "hf-metadata")
        q1 = MODEL.parents[2] / "runs/q1"
        inputs = json.loads((q1 / "inputs/inputs.json").read_bytes())
        refs = json.loads((q1 / "windows/summary.json").read_bytes())["trials"]["A"]["outputs"]
        self.assertEqual(len(inputs["cases"]), 6)
        self.assertEqual(tok.eos_token_ids, tuple(inputs["eos_ids"]))
        for marker, ids in inputs["special"].items():
            self.assertEqual(tok.encode(marker), ids)
        for case in inputs["cases"]:
            with self.subTest(case=case["name"]):
                rendered = case["rendered"]
                self.assertEqual(tok.render_chat(case["messages"][0]["content"],
                                                enable_thinking=inputs["enable_thinking"]), rendered)
                self.assertEqual(tok.encode(rendered), case["ids"])
                self.assertEqual(tok.decode(case["ids"]), rendered)
                outputs = [r for r in refs if r["case"] == case["name"]]
                self.assertTrue(outputs)
                for output in outputs:
                    self.assertEqual(tok.decode(output["tokens"], skip_special_tokens=True),
                                     output["text"])


def make_model(*, scale_residuals=True):
    # Reuse Q4's real small HC, PLE, GDN, QSA and routed expert arithmetic.
    # Each group owns its own state. Only the first group has a PLE.
    first, second = make_unit(), make_unit()
    blocks = list(first.blocks + second.blocks)
    blocks[5] = replace(blocks[5], ple=None)
    for i in (3, 7):
        qsa = blocks[i].mixer
        cfg = replace(qsa.cfg, max_seq_len=1024, indexer_top_k=2048)
        blocks[i] = replace(blocks[i], mixer=replace(qsa, cfg=cfg))
    if scale_residuals:
        # Initialize mixer output projections for the depth of the residual
        # stack. The unscaled Q4 weights are also exercised separately.
        for block in blocks:
            mixer = block.mixer
            projection = mixer.proj_out if isinstance(mixer, Qwen4GDN) else mixer.proj_o
            projection.keywords["weight"].div_((2 * len(blocks)) ** 0.5)
    rng = torch.Generator().manual_seed(71)
    down = torch.randn(8, 128, generator=rng) / 128**0.5
    up = torch.randn(128, 8, generator=rng) / 8**0.5
    head = torch.randn(257, 32, generator=rng) / 32**0.5

    def mix(x):
        return hc_head_mix(x, torch.ones(128), lambda z: F.linear(z, down),
                           lambda z: F.linear(z, up))

    def logits(x):
        # Keep the real vocabulary indices for EOS/EOG and avoid a large
        # dense projection for the unused rows in this small CPU fixture.
        return F.pad(F.linear(x, head), (0, 248320 - len(head)), value=-100.)

    return Qwen4TextModel(first.embed_fn, 4, blocks, mix, logits)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.addCleanup(self.model.close)
        self.state = self.model.new_state()
        self.prompt = [3, 7, 11, 17]

    def check_state(self, actual, expected, *, exact=True):
        self.assertEqual(actual.seq_len, expected.seq_len)
        for group in ("gdn", "ple", "qsa"):
            layers = getattr(actual, group)
            other = getattr(expected, group)
            self.assertEqual(layers.keys(), other.keys())
            for i, layer in layers.items():
                if group == "qsa":
                    self.assertEqual(layer.seq_len, actual.seq_len)
                for name, value in vars(layer).items():
                    ref = getattr(other[i], name)
                    if isinstance(value, torch.Tensor):
                        if exact:
                            torch.testing.assert_close(value, ref, atol=0, rtol=0)
                        else:
                            torch.testing.assert_close(value, ref, atol=1e-5, rtol=1e-4)
                    else:
                        self.assertEqual(value, ref)

    def test_topology_and_last_position_only(self):
        m = self.model
        self.assertEqual(set(self.state.gdn), {0, 1, 2, 4, 5, 6})
        self.assertEqual(set(self.state.qsa), {3, 7})
        self.assertEqual(set(self.state.ple), {1})
        blocks = list(m.blocks)
        blocks[5] = replace(blocks[5], ple=blocks[1].ple)
        with self.assertRaisesRegex(ValueError, "PLE"):
            Qwen4TextModel(m.embed_fn, 4, blocks, m.head_mix_fn, m.lm_head_fn)
        with (patch.object(m, "head_mix_fn", wraps=m.head_mix_fn) as mix,
              patch.object(m, "lm_head_fn", wraps=m.lm_head_fn) as head):
            last, nodes = m.prefill(self.prompt, self.state, prefill_chunk=3, record_nodes=True)
            self.assertEqual(last.shape, (1, 248320))
            self.assertEqual(nodes["l_last-7"].shape, (4, 4, 32))
            torch.testing.assert_close(mix.call_args.args[0], nodes["l_last-7"][-1:])
            self.assertEqual(mix.call_count, 1)
            self.assertEqual(head.call_count, 1)
            self.assertEqual(head.call_args.args[0].shape, (1, 32))
        whole = m.forward_chunk(self.prompt, m.new_state(), all_logits=True)
        self.assertEqual(whole.shape, (4, 248320))
        torch.testing.assert_close(last, whole[-1:], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(m.forward_chunk(self.prompt, m.new_state()), whole[-1:])

    def test_prefill_partitions_and_stepwise_decode(self):
        self.check_partitions(self.model, scaled=True)

    def test_unscaled_q4_weights_across_chunk_boundaries(self):
        m = make_model(scale_residuals=False)
        self.addCleanup(m.close)
        self.check_partitions(m, scaled=False)

    def check_partitions(self, m, *, scaled):
        ids = [(i * 37) % 251 for i in range(257)]
        ids[126:129] = [248044, 248046, 248044]
        step = m.new_state()
        residuals = []
        for i, token in enumerate(ids, 1):
            last, trace = m.forward_chunk([token], step, record_nodes=True)
            residuals.append(trace["l_last-7"])
            if i not in (32, 128, 257):
                continue
            for size in (128, 31):
                with self.subTest(length=i, chunk=size):
                    state = m.new_state()
                    out, nodes = m.prefill(ids[:i], state, prefill_chunk=size, record_nodes=True)
                    self.assertEqual(state.seq_len, i)
                    self.assertEqual(nodes["l_last-7"].shape, (i, 4, 32))
                    torch.testing.assert_close(out, last, atol=1e-5, rtol=1e-4)
                    if scaled:
                        torch.testing.assert_close(nodes["l_last-7"], torch.cat(residuals),
                                                   atol=1e-5, rtol=1e-4)
                        self.check_state(state, step, exact=False)
                    else:
                        self.check_unscaled_cache(state, step)
                    next_step = m.forward_chunk([7], step.clone())
                    torch.testing.assert_close(m.forward_chunk([7], state), next_step,
                                               atol=1e-5, rtol=1e-4)
            if i <= 128:
                whole = m.forward_chunk(ids[:i], m.new_state(), all_logits=True)
                torch.testing.assert_close(whole[-1:], last, atol=1e-5, rtol=1e-4)

    def check_unscaled_cache(self, state, step):
        # With two unscaled groups, FP32 triangular solves and recurrent
        # updates can amplify isolated rounding errors in the final QSA.
        # Check both the cache norm and its effect on subsequent predictions.
        self.assertEqual(state.seq_len, step.seq_len)
        for layer, cache in state.qsa.items():
            self.assertEqual(cache.seq_len, step.seq_len)
            for key in ("k_cache", "v_cache", "indexer_k_raw", "indexer_k_pooled"):
                actual = getattr(cache, key)
                expected = getattr(step.qsa[layer], key)
                error = (actual - expected).norm() / expected.norm()
                self.assertLess(error.item(), 1e-5, (layer, key))

    def test_generation_limits_and_pending_token(self):
        m, state = self.model, self.state
        for prompt in ([], [1] * 1024, [1] * 1025, [-1], [1.5]):
            with self.assertRaises(ValueError):
                m.generate(prompt, state)
        for options in ({"max_new_tokens": -1}, {"prefill_chunk": 0}, {"prefill_chunk": 129}):
            with self.assertRaises(ValueError):
                m.generate(self.prompt, state, **options)
        self.assertEqual(m.generate(self.prompt, state, max_new_tokens=0)["tokens"], [])
        self.check_state(state, m.new_state())
        result = m.generate([1] * 1023, state, max_new_tokens=64)
        self.assertEqual(len(result["tokens"]), 1)
        self.assertEqual(result["stop_reason"], "max_context")
        self.assertEqual(state.seq_len, 1023)
        before = state.clone()
        with self.assertRaises(ValueError):
            m.generate(result["tokens"], state)
        self.check_state(state, before)
        m.forward_chunk(result["tokens"], state)
        self.assertEqual(state.seq_len, 1024)
        with self.assertRaises(ValueError):
            m.forward_chunk([1], state)
        state.reset()
        self.assertEqual(state.seq_len, 0)
        self.assertEqual(m.generate([2], state, max_context=3)["tokens"],
                         m.generate([2], m.new_state(), max_context=3)["tokens"])

    def test_continue_and_reset(self):
        m, state = self.model, self.state
        first = m.generate(self.prompt, state, max_new_tokens=3)
        greedy_state = m.new_state()
        ids = self.prompt
        for token in first["tokens"]:
            scores = m.forward_chunk(ids, greedy_state)
            self.assertEqual(token, scores.argmax().item())
            ids = [token]
        self.check_state(state, greedy_state)
        self.assertEqual(state.seq_len, len(self.prompt) + 2)
        prefix = self.prompt + first["tokens"][:-1]
        expected = m.new_state()
        m.prefill(prefix, expected)
        self.check_state(state, expected, exact=False)
        second = m.generate(first["tokens"][-1:], state, max_new_tokens=2)
        full = m.new_state()
        combined = m.generate(self.prompt, full, max_new_tokens=5)
        self.assertEqual(first["tokens"] + second["tokens"], combined["tokens"])
        self.check_state(state, full)
        state.reset()
        repeated = m.generate(self.prompt, state, max_new_tokens=5)
        self.assertEqual(repeated["tokens"], combined["tokens"])
        self.check_state(state, full)

    def assert_normal_state(self, state):
        for group in (state.gdn, state.ple, state.qsa):
            for i, layer in group.items():
                for name, value in vars(layer).items():
                    if isinstance(value, torch.Tensor):
                        self.assertFalse(value.is_inference(), (i, name))

    def test_inference_reset_and_layer_failure(self):
        m = self.model
        for fail in (False, True):
            with self.subTest(fail=fail):
                with torch.inference_mode(fail):
                    slot = m.new_state()
                self.assert_normal_state(slot)
                with torch.inference_mode():
                    m.prefill([1, 2], slot)
                    self.assert_normal_state(slot.clone())
                self.assert_normal_state(slot)
                layer = next(iter(slot.gdn.values()))
                version = slot._version
                if fail:
                    with torch.inference_mode():
                        layer.conv_state = layer.conv_state.clone()
                    self.assertTrue(layer.conv_state.is_inference())

                    def interrupt():
                        self.assertGreater(slot._version, version)
                        self.assertTrue(torch.is_inference_mode_enabled())
                        layer.conv_state.zero_()
                        raise LookupError("partial reset")

                    with patch.object(layer, "reset", interrupt):
                        with self.assertRaisesRegex(LookupError, "partial reset"):
                            slot.reset()
                    self.assertGreater(slot._version, version)
                slot.reset()
                self.assertGreater(slot._version, version)
                self.assertFalse(slot._busy)
                fresh = m.new_state()
                logits = m.prefill(self.prompt, slot)
                self.assertFalse(logits.is_inference())
                self.assert_normal_state(slot)
                torch.testing.assert_close(logits, m.prefill(self.prompt, fresh), atol=0, rtol=0)
                self.check_state(slot, fresh)

    def test_callback_slot_guard_and_recovery(self):
        m, slot = self.model, self.state
        control = m.new_state()
        for state in (slot, control):
            m.prefill([1], state)
            m.forward_chunk([2], state)
            self.assertFalse(state._busy)
        version = slot._version
        with self.assertRaisesRegex(RuntimeError, "slot is busy"):
            m.generate(self.prompt, slot, max_new_tokens=2, on_token=lambda _: m.prefill([3], slot))
        self.assertFalse(slot._busy)
        self.assertEqual(slot._version, version)
        self.check_state(slot, control)
        expected = m.generate(self.prompt, control, max_new_tokens=2)
        seen = []

        def callback(token):
            seen.append(token)
            for operation in (lambda: m.prefill([3], slot), lambda: m.forward_chunk([3], slot),
                              lambda: m.generate([3], slot), slot.reset, lambda: slot.copy_from(control)):
                with self.assertRaisesRegex(RuntimeError, "slot is busy"):
                    operation()
                self.assertTrue(slot._busy)
                self.assertEqual(slot._version, version)

        out = m.generate(self.prompt, slot, max_new_tokens=2, on_token=callback)
        self.assertEqual(seen, expected["tokens"])
        self.assertEqual(out["tokens"], expected["tokens"])
        self.assertFalse(slot._busy)
        self.assertEqual(slot._version, version + 1)
        self.check_state(slot, control)
        for state in (slot, control):
            m.forward_chunk(seen[-1:], state)
        self.check_state(slot, control)

    def test_stop_ids_and_ignore_eos(self):
        for token in EOS + EOG:
            for ignore in (False, True):
                with self.subTest(token=token, ignore=ignore):
                    state = self.model.new_state()
                    output = self.model.generate(self.prompt, state, forced_tokens=[token, 5],
                                                 max_new_tokens=2, ignore_eos=ignore)
                    stop = token in EOS and not ignore
                    self.assertEqual(output["tokens"], [token] if stop else [token, 5])
                    self.assertEqual(output["stop_reason"], "eos" if stop else "max_new_tokens")
                    self.assertEqual(output["early_eos"], stop)
                    self.assertEqual(state.seq_len, len(self.prompt) + (0 if stop else 1))

    def test_forced_prefix_trace(self):
        m = self.model
        forced = [7, 248064, 19]
        emitted = []
        result = m.generate(self.prompt, self.state, forced_tokens=forced, on_token=emitted.append)
        self.assertEqual(result["tokens"], forced)
        self.assertEqual(emitted, forced)
        self.assertEqual(result["stop_reason"], "forced_tokens")
        self.assertEqual(len(result["forced_trace"]), len(forced))
        ref = m.new_state()
        for step, target in enumerate(forced):
            scores = m.prefill(self.prompt if not step else [forced[step - 1]], ref)[0]
            indices = scores.argsort(descending=True)[:10].tolist()
            trace = result["forced_trace"][step]
            self.assertEqual(trace["token"], target)
            self.assertEqual(trace["top10"], [(i, scores[i].item()) for i in indices])
            self.assertEqual(trace["rank"], 1 + (scores > scores[target]).sum().item())
            self.assertEqual(trace["logit"], scores[target].item())
            self.assertEqual(trace["gap"], (scores.max() - scores[target]).item())
        self.check_state(self.state, ref)

    def test_cancel_and_failure_rollback(self):
        m, state = self.model, self.state
        m.prefill([3, 9], state)
        before = state.clone()
        cancel = Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            m.generate(self.prompt, state, cancel=cancel)
        self.check_state(state, before)
        cancel.clear()
        with self.assertRaises(CancelledError):
            m.generate(self.prompt, state, on_token=lambda _: cancel.set(), cancel=cancel,
                       max_new_tokens=1)
        self.check_state(state, before)
        cancel.clear()
        for error in (CancelledError, RuntimeError):
            calls = 0
            original = m.blocks[7].mixer.forward

            def interrupt(*args, **kwargs):
                nonlocal calls
                out = original(*args, **kwargs)
                calls += 1
                if calls == 2:
                    if error is CancelledError:
                        cancel.set()
                    else:
                        raise RuntimeError("injected")
                return out

            for method, size in (("prefill", 2), ("generate", 2), ("generate", 128)):
                calls = 0
                cancel.clear()
                with patch.object(m.blocks[7].mixer, "forward", interrupt):
                    with self.assertRaises(error):
                        getattr(m, method)(self.prompt, state, prefill_chunk=size, cancel=cancel)
                self.assertEqual(calls, 2)
                self.check_state(state, before)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            m.generate(self.prompt, state, forced_tokens=[4, 248320])
        self.check_state(state, before)
        expected = m.generate(self.prompt, before, max_new_tokens=2)
        result = m.generate(self.prompt, state, max_new_tokens=2)
        self.assertEqual(result["tokens"], expected["tokens"])
        self.check_state(state, before)

    def test_slot_interleaving(self):
        m, a, b = self.model, self.state, self.model.new_state()
        first = m.generate(self.prompt, a, max_new_tokens=3)
        before = a.clone()
        m.generate([50, 73, 1], b, max_new_tokens=4)
        self.check_state(a, before)
        other = b.clone()
        a.reset()
        again = m.generate(self.prompt, a, max_new_tokens=3)
        self.assertEqual(again["tokens"], first["tokens"])
        self.check_state(a, before)
        self.check_state(b, other)


@unittest.skipUnless(os.getenv("Q4_MODEL_DIR"), "Set Q4_MODEL_DIR for native expert handles")
class NativeModelTests(unittest.TestCase):
    def test_construction_topology_head_and_cleanup(self):
        spec = Qwen4Spec.parse(json.loads((MODEL.parent / "hf-metadata/config.json").read_bytes()))
        dll = MODEL.parents[2] / "runtime/b13735/win"
        with WeightStore(MODEL, rehash=False) as store, GroupedBackend(dll, "cpu") as cpu:
            # Load actual dense weights on CPU. The packed bank needs only
            # metadata for construction. Exercise the actual Q6_K head on a
            # small row tile through the native CPU backend.
            dense = {}
            for name, tensor in store.tensors.items():
                if placement(name) == "cuda" and tensor.type in (0, 30):
                    dtype = torch.float32 if tensor.type == 0 else torch.bfloat16
                    data = store.rows(name, 0, tensor.dims[1] if len(tensor.dims) == 2 else 1)
                    dense[name] = torch.frombuffer(bytearray(data), dtype=dtype).reshape(
                        tensor.dims[::-1])
            output = store.tensors["output.weight"]
            self.assertEqual(output.dtype, "Q6_K")
            self.assertEqual(output.dims, (2048, 248320))
            self.assertNotIn("output_norm.weight", store.tensors)
            raw = store.rows("output.weight", 0, 32)
            with cpu.upload(output.type, 2048, raw) as tile:
                def linear(name, x):
                    self.assertEqual(name, "output.weight")
                    return tile(x)

                resident = SimpleNamespace(dense=dense,
                                           bank=SimpleNamespace(ts=store.tensors, linear=linear))
                for index in (0, 19, 39):
                    with self.subTest(layer=index):
                        key = f"blk.{index}.hc_ffn_norm.weight"
                        weight = dense.pop(key)
                        with self.assertRaisesRegex(KeyError, key):
                            Qwen4TextModel.from_resident(store, resident, cpu, spec)
                        self.assertEqual(store.leases, 0)
                        self.assertFalse(cpu.children)
                        dense[key] = weight
                with Qwen4TextModel.from_resident(store, resident, cpu, spec) as model:
                    self.assertEqual(len(model.blocks), 40)
                    self.assertEqual(spec.ple_indices, (1,))
                    self.assertEqual([i for i, b in enumerate(model.blocks) if b.ple], [1])
                    self.assertEqual([b.moe.layer for b in model.blocks], list(range(40)))
                    self.assertEqual([type(b.mixer) for b in model.blocks],
                                     [Qwen4GDN, Qwen4GDN, Qwen4GDN, Qwen4QSA] * 10)
                    handles = [b.moe.experts for b in model.blocks]
                    self.assertEqual(store.leases, 40)
                    self.assertEqual(cpu.children, set(handles))
                    x = torch.randn(2, 4, 2048, generator=torch.Generator().manual_seed(9))
                    ref = hc_head_mix(x, dense["output_hc_norm.weight"],
                                      lambda z: F.linear(z, dense["output_hc_down.weight"].float()),
                                      lambda z: F.linear(z, dense["output_hc_up.weight"].float()))
                    mixed = model.head_mix_fn(x)
                    torch.testing.assert_close(mixed, ref, atol=0, rtol=0)
                    logits = model.lm_head_fn(mixed)
                    torch.testing.assert_close(logits, tile(ref), atol=0, rtol=0)
                    # Quantized GGML matmul also quantizes its input. Use
                    # Q2's operator criteria against the dequantized FP32
                    # reference, separately from the exact dispatch check.
                    expected = F.linear(ref, cpu.decode(output.type, 2048, raw))
                    self.assertLess(((logits - expected).norm() / expected.norm()).item(), 0.04)
                    cosine = F.cosine_similarity(logits.flatten(), expected.flatten(), dim=0)
                    self.assertGreater(cosine.item(), 0.999)
                model.close()
                self.assertEqual(store.leases, 0)
                self.assertFalse(cpu.children)
                self.assertTrue(all(not handle.ptr for handle in handles))
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    model.new_state()


class RegistryTests(unittest.TestCase):
    def test_model_registration_and_factory(self):
        for name in ("qwen4_moe", "qwen4_moe_text"):
            self.assertIs(MODEL_REGISTRY[name], Qwen4TextModel)
            cfg = SimpleNamespace(text_config=SimpleNamespace(model_type=name))
            with self.assertRaisesRegex(NotImplementedError, "Qwen4TextModel.from_resident"):
                build_model(cfg)
        with self.assertRaisesRegex(ValueError, "Unsupported model_type"):
            build_model(SimpleNamespace(text_config=SimpleNamespace(model_type="unknown")))

    def test_no_transformers_import(self):
        code = """
import sys
sys.modules["transformers"] = None
from nanovllm.models.registry import MODEL_REGISTRY
from nanovllm.models.qwen4_moe import Qwen4TextModel
assert set(MODEL_REGISTRY) == {"qwen3", "qwen3_5", "qwen3_5_text", "qwen4_moe", "qwen4_moe_text"}
assert MODEL_REGISTRY["qwen4_moe"] is Qwen4TextModel
assert MODEL_REGISTRY["qwen4_moe_text"] is Qwen4TextModel
assert "nanovllm.models.qwen3" not in sys.modules
assert "nanovllm.models.qwen3_5" not in sys.modules
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_factory_arguments(self):
        # The CPU environment lacks the legacy GPU runner dependencies.
        # Substitute the constructors only, keeping the real lazy registry.
        class Legacy:
            def __init__(self, *args, **kwargs):
                self.args, self.kwargs = args, kwargs

        class Qwen3(Legacy):
            pass

        class Qwen35(Legacy):
            pass

        modules = {
            "nanovllm.models.qwen3": SimpleNamespace(Qwen3ForCausalLM=Qwen3),
            "nanovllm.models.qwen3_5": SimpleNamespace(Qwen3_5ForCausalLM=Qwen35),
        }
        with patch.dict(sys.modules, modules):
            for name in ("qwen3", "qwen3_5", "qwen3_5_text"):
                text = SimpleNamespace(model_type=name)
                config = SimpleNamespace(text_config=text, enable_mtp=True)
                model = build_model(config)
                self.assertIs(type(model), Qwen3 if name == "qwen3" else Qwen35)
                self.assertEqual(model.args, (text,))
                self.assertEqual(model.kwargs, {} if name == "qwen3" else {"enable_mtp": True})


if __name__ == "__main__":
    unittest.main()
