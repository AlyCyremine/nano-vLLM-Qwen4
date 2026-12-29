"""Run from the project root: python -m unittest discover -s tests -p test_q0.py."""
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.scheduler import Scheduler
from nanovllm.sampling_params import SamplingParams
from scripts.qwen35_paths import FIXTURES, ROOT, model_path, paths


def make_engine(mtp=False, blocks=8, chunk=128):
    cfg = SimpleNamespace(
        max_num_seqs=2, max_num_batched_tokens=chunk, max_model_len=1024,
        eos=99, kvcache_block_size=256, num_kvcache_blocks=blocks,
        is_hybrid_model=True, enable_mtp=mtp, num_speculative_tokens=3 if mtp else 0,
        max_num_state_slots=2, enable_prefix_caching=False,
    )
    engine = object.__new__(LLMEngine)
    engine.scheduler = Scheduler(cfg)
    engine.tokenizer = SimpleNamespace(encode=lambda text: [1] * (2 * len(text)))
    return engine


class RequestTests(unittest.TestCase):
    def check_free(self, scheduler):
        self.assertTrue(scheduler.is_finished())
        bm = scheduler.block_manager
        self.assertEqual(len(bm.free_block_ids), len(bm.blocks))
        self.assertEqual(set(bm.free_block_ids), set(range(len(bm.blocks))))
        self.assertFalse(bm.used_block_ids)
        self.assertTrue(all(b.ref_count == 0 for b in bm.blocks))
        self.assertEqual(scheduler.state_manager.num_free_slots, 2)
        self.assertEqual(scheduler.state_manager.num_used_slots, 0)

    def test_invalid_inputs_and_tokenization(self):
        for mtp in (False, True):
            engine = make_engine(mtp)
            for prompt in ([], "", [1]*1024, [1]*1025, "x"*512):
                with self.assertRaises(ValueError):
                    engine.add_request(prompt, SamplingParams())
            for budget in (0, -1, 1.5, True):
                with self.assertRaises(ValueError):
                    engine.add_request([1], SamplingParams(max_tokens=budget))
            self.check_free(engine.scheduler)

    def test_batch_admission_is_atomic(self):
        engine = make_engine()
        for params in (SamplingParams(), [SamplingParams()]):
            with self.assertRaises(ValueError):
                engine.generate([[1], [1]*1024], params, use_tqdm=False)
            self.check_free(engine.scheduler)

    def test_lengths_and_reuse(self):
        for mtp in (False, True):
            engine = make_engine(mtp, blocks=4)
            sc = engine.scheduler
            params = SamplingParams(max_tokens=8)
            for length in (1, 255, 256, 257, 513, 1016, 1020, 1022, 1023):
                engine.add_request([1]*length, params)
                seq = sc.waiting[0]
                for _ in range(30):
                    batch, prefill = sc.schedule()
                    count = seq.num_scheduled_tokens
                    if not prefill:
                        self.assertLessEqual(count, min(1024-len(seq), 8-seq.num_completion_tokens))
                    tokens = [[7]*count] if mtp and not prefill else [7]
                    sc.postprocess(batch, tokens, prefill)
                    if sc.is_finished():
                        break
                self.assertEqual(len(seq), min(length+8, 1024))
                self.assertEqual(params.max_tokens, 8)
                self.check_free(sc)

    def test_mtp_oversized_result_and_eos(self):
        for budget, emitted, wanted in [(3, [4,5,6], [3,4,5]), (8, [4,99,6], [3,4,99])]:
            engine = make_engine(True)
            sc = engine.scheduler
            engine.add_request([1], SamplingParams(max_tokens=budget))
            batch, pre = sc.schedule()
            sc.postprocess(batch, [3], pre)
            batch, pre = sc.schedule()
            sc.postprocess(batch, [emitted], pre)
            self.assertEqual(batch[0].completion_token_ids, wanted)
            self.check_free(sc)

    def test_mixed_budgets(self):
        engine = make_engine(True)
        sc = engine.scheduler
        for cap in (2, 6):
            engine.add_request([1], SamplingParams(max_tokens=cap))
        batch, pre = sc.schedule()
        sc.postprocess(batch, [3,3], pre)
        batch, pre = sc.schedule()
        self.assertEqual([s.num_scheduled_tokens for s in batch], [1,4])
        sc.postprocess(batch, [[4],[4]], pre)
        batch, pre = sc.schedule()
        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0].num_scheduled_tokens, 4)
        sc.postprocess(batch, [[5,6,7,8]], pre)
        self.check_free(sc)

    def test_cancel_queued_partial_and_running(self):
        for mtp in (False, True):
            engine = make_engine(mtp)
            sc = engine.scheduler
            for rounds in (0,1,3):
                key = engine.add_request([1]*300, SamplingParams())
                seq = sc.waiting[0]
                for _ in range(rounds):
                    batch, pre = sc.schedule()
                    sc.postprocess(batch, [2], pre)
                seq.mtp_pending_tokens = [2]
                seq.mtp_pending_hiddens = object()
                self.assertTrue(engine.cancel_request(key))
                self.assertFalse(engine.cancel_request(key))
                self.assertIsNone(seq.mtp_pending_hiddens)
                self.assertFalse(seq.mtp_pending_tokens)
                self.assertEqual(seq.state_slot, -1)
                self.check_free(sc)

    def test_kv_pressure_and_empty_scheduler(self):
        engine = make_engine(blocks=1)
        with self.assertRaisesRegex(ValueError, 'KV capacity'):
            engine.add_request([1]*256, SamplingParams(max_tokens=2))
        with self.assertRaisesRegex(RuntimeError, 'No schedulable'):
            engine.scheduler.schedule()
        self.check_free(engine.scheduler)


class PathTests(unittest.TestCase):
    def test_priority(self):
        with patch.dict(os.environ, {"QWEN3_5_2B_PATH": ""}):
            self.assertEqual(model_path(), ROOT / ".cache" / "Qwen3.5-2B")
            os.environ["QWEN3_5_2B_PATH"] = "from-env"
            self.assertEqual(model_path(), Path("from-env").resolve())
            self.assertEqual(model_path("explicit"), Path("explicit").resolve())

    def test_output_guards(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            folder = Path(tmp)
            model = folder / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            argv = ["--model-dir", str(model), "--output-dir"]
            report = paths(report="check.json", argv=argv+[tmp]).report
            report.write_text("old")
            for dest in (folder, model, FIXTURES):
                with self.assertRaises(SystemExit):
                    paths(report="check.json", argv=argv+[str(dest)])
            self.assertEqual(report.read_text(), "old")


if __name__ == "__main__":
    unittest.main()
