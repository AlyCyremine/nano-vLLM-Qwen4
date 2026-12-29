"""Q1 config tests using only local files and the isolated qwen4 environment."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.layers.layernorm import RMSNormGated
import torch
from nanovllm.qwen4_config import Qwen4Spec
from scripts.qwen4_inputs import META
from scripts.qwen4_download import FILES, REV


class Qwen4Tests(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads((META / "config.json").read_text())
        self.text = self.raw["text_config"]

    def test_full_and_indexed(self):
        original = copy.deepcopy(self.raw)
        spec = Qwen4Spec.parse(self.raw)
        self.assertEqual((spec.layers.count("GDN"), spec.layers.count("QSA")), (30, 10))
        self.assertEqual(self.raw, original)
        self.text["layer_types"][3::4] = ["indexed_attention"] * 10
        self.assertEqual(Qwen4Spec.parse(self.text), spec)
        self.assertEqual(spec.ple_indices, (1,))
        self.assertEqual((spec.num_experts, spec.top_k, spec.shared_width), (256, 8, 512))

    def test_invalid_layer(self):
        for bad in ("unknown", "full_attention", None):
            self.text["layer_types"][0] = bad
            with self.assertRaisesRegex(ValueError, r"layer_types\[0\]"):
                Qwen4Spec.parse(self.text)

    def test_wrong_model(self):
        for obj in (self.raw, self.text):
            name = obj["model_type"]
            obj["model_type"] = "qwen3_5"
            with self.assertRaisesRegex(ValueError, "model_type"):
                Qwen4Spec.parse(self.raw)
            obj["model_type"] = name

    def test_invalid_geometry(self):
        for field in ("num_hidden_layers", "num_experts", "num_experts_per_tok",
                      "shared_expert_intermediate_size", "ple_layer_ids", "layer_types",
                      "output_gate_type", "eos_token_id"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                Qwen4Spec.parse(dict(self.text, **{field: 0}))

    def test_config(self):
        config = Config(str(META))
        self.assertEqual(config.qwen4_spec, Qwen4Spec.parse(self.raw))
        self.assertEqual((config.num_full_attention_layers, config.num_linear_attention_layers),
                         (10, 30))
        self.assertFalse(config.enable_prefix_caching)
        self.assertTrue(config.enforce_eager)

    def test_generation_stops(self):
        cfg = Config(str(META), num_kvcache_blocks=4, max_num_state_slots=1)
        self.assertEqual(cfg.qwen4_spec.ple_eos_token_id, 248044)
        self.assertEqual(cfg.stop_token_ids, {248044, 248046})
        for tok, ignore, finished in [(248044, False, True), (248046, False, True),
                                      (248063, False, False), (248044, True, False)]:
            sc = Scheduler(cfg)
            sc.add(Sequence([7], SamplingParams(max_tokens=2, ignore_eos=ignore)))
            batch, prefill = sc.schedule()
            sc.postprocess(batch, [tok], prefill)
            self.assertEqual(sc.is_finished(), finished)
            self.assertEqual(sc.state_manager.num_free_slots, int(finished))

    def test_gdn_gates(self):
        x, gate = torch.tensor([[1., -2.]]), torch.tensor([[-2., 0.]])
        norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        layer = RMSNormGated(2, activation=Qwen4Spec.parse(self.raw).output_gate_type)
        torch.testing.assert_close(layer(x, gate), norm * gate.sigmoid())
        torch.testing.assert_close(RMSNormGated(2)(x, gate), norm * torch.nn.functional.silu(gate))
        with self.assertRaises(ValueError):
            RMSNormGated(2, activation="relu")

    def test_old_config_preserved(self):
        old = SimpleNamespace(model_type="qwen3_5_text", num_hidden_layers=2,
                              max_position_embeddings=4096,
                              layer_types=["linear_attention", "full_attention"])
        with patch("nanovllm.config.AutoConfig.from_pretrained", return_value=old):
            cfg = Config(str(META))
        self.assertIsNone(cfg.qwen4_spec)
        self.assertEqual(cfg.num_full_attention_layers, 1)
        self.assertEqual(cfg.text_config.layer_types[1], "full_attention")

    def test_download_lock(self):
        import csv
        with (Path(__file__).resolve().parents[2] / "runs/gsq-sources.csv").open() as f:
            rows = list(csv.DictReader(f))
        for name, size, digest in FILES:
            entries = [r for r in rows if r["file"] == name and r["rev"] == REV]
            self.assertEqual([(int(r["bytes"]), r["sha256"]) for r in entries], [(size, digest)])


if __name__ == "__main__":
    unittest.main()
