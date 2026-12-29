"""Unit tests for Q5 CLI, evaluation harness, and PowerShell trial routing."""
from concurrent.futures import CancelledError
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import qwen4_cli as cli
import qwen4_q5 as q5
from nanovllm.weights.manifest import LOCK, REV
from nanovllm.weights.tokenizer import Qwen4Tokenizer, render_chat

MODEL = Path(os.getenv("Q4_MODEL_DIR", ROOT.parent /
                       "models/Qwen4-35B-A3B/GSQ-RCO-IQ3_XXS-Q8_0"))


class FakeTokenizer:
    eos_token_ids = (248046, 248044)
    render_chat = staticmethod(render_chat)

    def __init__(self, mapping=None):
        self._id_to_text = {
            248045: "<|im_start|>",
            248046: "<|im_end|>",
            248044: "<|endoftext|>",
            248068: "<think>",
            248069: "</think>",
        }
        if mapping:
            self._id_to_text.update(mapping)
        self._special = {248045, 248046, 248044, 248068, 248069}
        self._text_to_id = {v: k for k, v in self._id_to_text.items()}

    def encode(self, text):
        # Simple deterministic encoding for synthetic tests:
        # template header/tail become fixed tokens, " apple" becomes one token.
        ids = []
        i = 0
        while i < len(text):
            matched = None
            for marker in sorted(self._text_to_id, key=len, reverse=True):
                if text.startswith(marker, i):
                    matched = marker
                    break
            if matched is not None:
                ids.append(self._text_to_id[matched])
                i += len(matched)
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, token_ids, skip_special_tokens=False):
        parts = []
        for tid in token_ids:
            if skip_special_tokens and tid in self._special:
                continue
            if tid in self._id_to_text:
                parts.append(self._id_to_text[tid])
            elif 0 <= tid < 0x110000:
                parts.append(chr(tid))
            else:
                raise ValueError(f"Unknown token ID {tid}")
        return "".join(parts)


class FakeLayerState:
    def __init__(self, tensor, seq_len=0):
        self.buf = tensor
        self.seq_len = seq_len

    def reset(self):
        self.buf.zero_()
        self.seq_len = 0

    def clone(self):
        return FakeLayerState(self.buf.clone(), self.seq_len)


class FakeState:
    def __init__(self, seq_len=0):
        self.gdn = {0: FakeLayerState(torch.zeros(4))}
        self.ple = {1: FakeLayerState(torch.zeros(4))}
        self.qsa = {3: FakeLayerState(torch.zeros(4), seq_len)}
        self.seq_len = seq_len
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1
        for group in (self.gdn, self.ple, self.qsa):
            for layer in group.values():
                layer.reset()
        self.seq_len = 0

    def clone(self):
        copy = FakeState(self.seq_len)
        copy.gdn = {k: v.clone() for k, v in self.gdn.items()}
        copy.ple = {k: v.clone() for k, v in self.ple.items()}
        copy.qsa = {k: v.clone() for k, v in self.qsa.items()}
        copy.reset_calls = self.reset_calls
        return copy

    def _publish(self, work):
        self.gdn = work.gdn
        self.ple = work.ple
        self.qsa = work.qsa
        self.seq_len = work.seq_len


class FakeGenerateModel:
    def __init__(self, token_sequences, *, step_ms=None, stop_reason="eos"):
        self._seqs = list(token_sequences)
        self._idx = 0
        self._step_ms = step_ms
        self._stop_reason = stop_reason
        self.calls = []

    def new_state(self):
        return FakeState()

    def generate(self, prompt_ids, state, *, max_new_tokens=64, max_context=1024,
                 prefill_chunk=128, stop_token_ids=(248046, 248044), ignore_eos=False,
                 cancel=None, on_token=None, profile=False, forced_tokens=None):
        self.calls.append(list(prompt_ids))
        seq = self._seqs[self._idx] if self._idx < len(self._seqs) else []
        self._idx += 1
        seq = seq[:max_new_tokens]
        emitted = []
        for token in seq:
            emitted.append(token)
            if on_token is not None:
                on_token(token)
        steps = ([self._step_ms] * max(0, len(emitted) - 1)
                 if self._step_ms is not None
                 else ([10.0] * max(0, len(emitted) - 1)))
        return dict(
            tokens=emitted,
            stop_reason=self._stop_reason,
            early_eos=False,
            prefill_ms=1.5,
            first_token_ms=2.0 if emitted else 0.0,
            decode_step_ms=steps,
            decode_tok_s=(1000.0 * len(steps) / sum(steps)) if steps else 0.0,
            ple_reads=0,
            read_bytes=0,
            forced_trace=[],
        )


class CliValidationTests(unittest.TestCase):
    def setUp(self):
        self.parser = cli.build_parser()

    def test_validate_args_rejects_unsupported_and_invalid_options(self):
        cases = [
            ["--prompt", "hi", "--enable-mtp"],
            ["--prompt", "hi", "--image"],
            ["--prompt", "hi", "--image", "a.png"],
            ["--prompt", "hi", "--video"],
            ["--prompt", "hi", "--video", "a.mp4"],
            ["--prompt", "hi", "--cache-mib", "64"],
            ["--prompt", "hi", "--cache-mib", "-1"],
            ["--prompt", "hi", "--expert-policy", "gpu-cache"],
            ["--prompt", "hi", "--max-len", "2048"],
            ["--prompt", "hi", "--max-len", "1"],
            ["--prompt", "hi", "--prefill-chunk", "0"],
            ["--prompt", "hi", "--prefill-chunk", "129"],
            ["--prompt", "hi", "--max-new-tokens", "-1"],
            ["--prompt", "hi", "--threads", "0"],
            ["--prompt", "hi", "--binary", ""],
            ["--prompt", "hi", "--binary", " q5_bridge.dll"],
            ["--prompt", "hi", "--binary", "."],
            ["--prompt", "hi", "--binary", ".."],
            ["--prompt", "hi", "--binary", "sub/q5_bridge.dll"],
            ["--prompt", "hi", "--binary", "sub\\q5_bridge.dll"],
            ["--prompt", "hi", "--binary", "C:q5_bridge.dll"],
            ["--prompt", "hi", "--binary", "q5\0.dll"],
            [],
            ["--prompt", "   "],
            ["--prompt", "see <|image_pad|>"],
            ["--prompt", "hi", "--system", "use <|video_pad|>"],
            ["--ids", ""],
            ["--ids", "1,abc"],
            ["--ids", "-1"],
            ["--ids", "1.5"],
            ["--ids", "248320"],
            ["--ids", "248053"],
            ["--ids", "248076"],
            ["--ids", "1,2,3", "--max-len", "3"],
            ["--ids-file", "C:/nonexistent/q5_missing_ids.txt"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                args = self.parser.parse_args(argv)
                with self.assertRaises(ValueError):
                    cli.validate_args(args)

    def test_validate_args_parses_ids_and_ids_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ids.txt"
            path.write_text("1, 2\n3 4", encoding="utf-8-sig")
            args = self.parser.parse_args(["--ids", "10,20 30", "--ids-file", str(path)])
            fixed = cli.validate_args(args)
        self.assertEqual(fixed, [[10, 20, 30], [1, 2, 3, 4]])

    def test_main_rejects_bad_diag_log_before_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_parent = Path(tmp) / "does_not_exist" / "diag.json"
            existing = Path(tmp) / "existing.json"
            existing.write_text("{}", encoding="utf-8")
            with patch.object(cli, "load_model") as loader:
                for target in (missing_parent, existing):
                    with self.subTest(target=str(target)):
                        err = StringIO()
                        with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                            cli.main(["--prompt", "hi", "--diag-log", str(target)])
                        self.assertEqual(ctx.exception.code, 2)
                loader.assert_not_called()

    def test_subprocess_enable_mtp_and_missing_diag_parent_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing_dir" / "diag.json"
            for extra in (["--enable-mtp"], ["--diag-log", str(missing)]):
                with self.subTest(extra=extra):
                    proc = subprocess.run(
                        [sys.executable, "-B", str(SCRIPTS / "qwen4_cli.py"),
                         "--prompt", "test", *extra],
                        cwd=ROOT, capture_output=True, text=True, timeout=30)
                    self.assertEqual(proc.returncode, 2, proc.stderr)


class RunRequestAndServeTests(unittest.TestCase):
    def test_thinking_mode_first_text_ms_starts_after_end_think(self):
        tok = FakeTokenizer({100: "think", 101: " ", 102: "\n", 103: "ok"})
        # Emit <think>, reasoning, </think>, whitespace, then visible body "ok".
        seen_at = {}
        clock = iter([10.0, 10.2, 10.5])  # started=10.0; final body at 10.2

        def fake_perf():
            return next(clock, 10.5)

        class StepModel(FakeGenerateModel):
            def generate(self, *args, on_token=None, **kwargs):
                seq = [248068, 100, 248069, 101, 102, 103, 248046]
                for i, tid in enumerate(seq):
                    on_token(tid)
                    seen_at[tid] = i
                return dict(tokens=seq, stop_reason="eos", early_eos=True,
                            prefill_ms=1.0, first_token_ms=2.0,
                            decode_step_ms=[5.0] * (len(seq) - 1),
                            decode_tok_s=200.0, ple_reads=0, read_bytes=0, forced_trace=[])

        with patch.object(cli, "perf_counter", fake_perf):
            result = cli.run_request(StepModel([]), tok, FakeState(), [1, 2],
                                     enable_thinking=True)
        # First call to perf_counter is `started` (10.0); only token 103 triggers publish timing (10.2).
        self.assertAlmostEqual(result["first_text_ms"], 200.0)
        self.assertEqual(result["text"], "think \nok")

    def test_thinking_mode_without_end_think_or_body_has_none_first_text_ms(self):
        tok = FakeTokenizer({100: "reason", 101: "\n"})
        for seq in ([248068, 100, 248046], [248068, 100, 248069, 101, 248046]):
            with self.subTest(seq=seq):
                result = cli.run_request(FakeGenerateModel([seq]), tok, FakeState(), [1],
                                         enable_thinking=True)
                self.assertIsNone(result["first_text_ms"])

    def test_partial_utf8_defers_first_text_ms(self):
        class PartialTokenizer(FakeTokenizer):
            def decode(self, token_ids, skip_special_tokens=False):
                if token_ids == [1]:
                    return "\ufffd"
                if token_ids == [1, 2]:
                    return "中"
                return ""

        clock = iter([1.0, 1.35])
        with patch.object(cli, "perf_counter", lambda: next(clock, 1.5)):
            buf = StringIO()
            with redirect_stdout(buf):
                result = cli.run_request(FakeGenerateModel([[1, 2]]), PartialTokenizer(),
                                         FakeState(), [10], stream=True)
        self.assertAlmostEqual(result["first_text_ms"], 350.0)
        self.assertEqual(result["text"], "中")
        self.assertEqual(buf.getvalue(), "中")

    def test_decode_metrics_none_when_fewer_than_two_tokens(self):
        tok = FakeTokenizer({10: "A"})
        for seq in ([], [10]):
            with self.subTest(seq=seq):
                result = cli.run_request(FakeGenerateModel([seq]), tok, FakeState(), [1])
                self.assertIsNone(result["decode_tok_s"])
                self.assertIsNone(result["decode_median_ms"])
                self.assertIsNone(result["decode_max_ms"])
        two = cli.run_request(FakeGenerateModel([[10, 10]], step_ms=25.0), tok, FakeState(), [1])
        self.assertAlmostEqual(two["decode_tok_s"], 40.0)
        self.assertAlmostEqual(two["decode_median_ms"], 25.0)
        self.assertAlmostEqual(two["decode_max_ms"], 25.0)

    def test_preserves_fenced_code_and_json_verbatim(self):
        code = "```python\ndef square(x):\n    return x * x\n```"
        payload = '```json\n{"name": "moon", "count": 3}\n```'
        for sample in (code, payload):
            with self.subTest(sample=sample):
                tok = FakeTokenizer()
                ids = tok.encode(sample)
                result = cli.run_request(FakeGenerateModel([ids]), tok, FakeState(), [1])
                self.assertEqual(result["text"], sample)

    def test_serve_resets_single_slot_and_writes_diag_log(self):
        tok = FakeTokenizer({10: "hi", 11: "中"})
        model = FakeGenerateModel([[10, 248046], [11, 248046]])
        created = []
        orig_new_state = model.new_state

        def tracked_state():
            st = orig_new_state()
            created.append(st)
            return st

        model.new_state = tracked_state
        with tempfile.TemporaryDirectory() as tmp:
            diag = Path(tmp) / "diag.json"
            args = SimpleNamespace(max_new_tokens=8, max_len=128, prefill_chunk=32,
                                   ignore_eos=False, stream=False, enable_thinking=False,
                                   diag_log=diag)
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                cli.serve(model, tok, [[1], [2]], args, load_s=1.25)
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].reset_calls, 2)
            self.assertEqual(out.getvalue().splitlines(), ["hi", "中"])
            err_rows = [json.loads(line) for line in err.getvalue().splitlines()]
            self.assertEqual([r["text"] for r in err_rows], ["hi", "中"])
            saved = json.loads(diag.read_text(encoding="utf-8"))
            self.assertEqual(saved["load_s"], 1.25)
            self.assertEqual([r["text"] for r in saved["requests"]], ["hi", "中"])
            with self.assertRaises(FileExistsError):
                cli.serve(model, tok, [[1]], args, load_s=0.1)


class Q5HarnessTests(unittest.TestCase):
    def test_guardrails_rejects_all_six_options(self):
        rejected = q5.guardrails()
        self.assertEqual(rejected, [
            "--enable-mtp", "--image", "--video",
            "--cache-mib 64", "--expert-policy gpu-cache", "--max-len 2048",
        ])

    def test_build_length_prompt_synthetic_and_bounds(self):
        tok = FakeTokenizer({
            30000: " apple",
            30001: "How many apples?",
            30002: "Reasoning effort is set to off.",
            30003: "system\n",
            30004: "user\n",
            30005: "assistant\n",
        })
        for bad in (0, -5, 1024, True, 1.5, 5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                q5.build_length_prompt(tok, bad)
        for size in (32, 128, 513, 960):
            with self.subTest(size=size):
                ids = q5.build_length_prompt(tok, size)
                self.assertEqual(len(ids), size)
                text = tok.decode(ids)
                self.assertTrue(text.startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"))
                self.assertTrue(text.endswith("<|im_end|>\n<|im_start|>assistant\n<think></think>"))

    @unittest.skipUnless(os.getenv("Q4_MODEL_DIR") or MODEL.is_dir(), "No local Deployment")
    def test_build_length_prompt_real_tokenizer(self):
        tok = Qwen4Tokenizer.from_dir(MODEL.parent / "hf-metadata")
        for size in (32, 128, 513, 960):
            with self.subTest(size=size):
                ids = q5.build_length_prompt(tok, size)
                self.assertEqual(len(ids), size)
                rendered = tok.decode(ids)
                self.assertTrue(rendered.startswith(
                    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                    "<|im_start|>user\nHow many apples?"))
                self.assertTrue(rendered.endswith(
                    "<|im_end|>\n<|im_start|>assistant\n<think></think>"))
                body = rendered.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
                tail = body.removeprefix("How many apples?")
                self.assertTrue(tail and set(tail.split(" apple")) == {""})

    def test_align_checks_l_last_result_norm_and_top10(self):
        def make_traces(top1=5):
            ref_last = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
            ref_norm = torch.tensor([[[2.0, 0.0, 2.0, 0.0]]])
            top10 = [(top1, 10.0)] + [(i, 9.0 - i * 0.1) for i in range(1, 10) if i != top1]
            while len(top10) < 10:
                top10.append((20 + len(top10), 1.0))
            return {
                "block": ([1, 2], 3, [{"l_last-39": ref_last, "result_norm": ref_norm},
                                      {"l_last-39": ref_last, "result_norm": ref_norm}],
                          [{"top10": top10}, {"top10": top10}]),
                "zh": ([4, 5], 6, [{"l_last-39": ref_last, "result_norm": ref_norm},
                                   {"l_last-39": ref_last, "result_norm": ref_norm}],
                       [{"top10": top10}, {"top10": top10}]),
            }

        class AlignModel:
            def __init__(self, last_err=0.0, norm_err=0.0, top1=5, nonfinite=False):
                self.last_err = last_err
                self.norm_err = norm_err
                self.top1 = top1
                self.nonfinite = nonfinite

            def forward_chunk(self, chunk, state, record_nodes=True):
                logits = torch.full((1, 40), -10.0)
                if self.nonfinite:
                    logits[0, 0] = float("nan")
                else:
                    logits[0, self.top1] = 10.0
                last = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]]) + self.last_err
                norm = torch.tensor([[2.0, 0.0, 2.0, 0.0]])
                if self.norm_err:
                    norm = torch.tensor([[0.0, 2.0, 0.0, 2.0]])  # orthogonal => cosine 0
                return logits, {"l_last-39": last, "result_norm": norm}

        failures = []
        state = FakeState()
        out = q5.align(AlignModel(), state, make_traces(), failures)
        self.assertEqual(failures, [])
        self.assertEqual(state.reset_calls, 2)
        self.assertTrue(out["block"][0]["top10"]["top1_match"])

        failures = []
        q5.align(AlignModel(last_err=5.0), FakeState(), make_traces(), failures)
        self.assertIn("block step 0 l_last-39", failures)
        self.assertIn("zh step 0 l_last-39", failures)

        failures = []
        q5.align(AlignModel(norm_err=1.0), FakeState(), make_traces(), failures)
        self.assertIn("block step 0 result_norm", failures)
        self.assertIn("zh step 0 result_norm", failures)

        failures = []
        q5.align(AlignModel(top1=9), FakeState(), make_traces(top1=5), failures)
        self.assertEqual(failures, ["block step 0 logits", "block step 1 logits"])

        with self.assertRaisesRegex(ValueError, "non-finite"):
            q5.align(AlignModel(nonfinite=True), FakeState(), make_traces(), [])

    def test_first_diff_and_replay(self):
        self.assertIsNone(q5.first_diff([1, 2, 3], [1, 2, 3]))
        self.assertEqual(q5.first_diff([1, 9, 3], [1, 2, 3]), 1)
        self.assertEqual(q5.first_diff([1, 2], [1, 2, 3]), 2)
        self.assertEqual(q5.first_diff([1, 2, 3, 4], [1, 2, 3]), 3)

        class ReplayModel:
            def generate(self, ids, state, *, forced_tokens, ignore_eos, **kwargs):
                assert ignore_eos is True
                trace = [dict(token=t, rank=i + 1, logit=10.0 - i, gap=float(i),
                              top10=[(k, 10.0 - k) for k in range(10)])
                         for i, t in enumerate(forced_tokens)]
                return dict(tokens=list(forced_tokens), forced_trace=trace)

        state = FakeState()
        ref = [10, 20, 30, 40, 50, 60]
        diag = q5.replay(ReplayModel(), state, [1, 2], ref, 1)
        self.assertEqual(state.reset_calls, 1)
        self.assertEqual(diag["forced_tokens"], [10, 20, 30, 40, 50])
        self.assertEqual(len(diag["top5"]), 5)
        self.assertEqual(diag["reference_token"], 20)
        self.assertEqual(diag["reference_rank"], 2)
        self.assertEqual(diag["logit_gap"], 1.0)

        longer = q5.replay(ReplayModel(), FakeState(), [1, 2], ref, len(ref))
        self.assertEqual(longer["forced_tokens"], ref)
        self.assertNotIn("top5", longer)

    def test_evaluate_preserves_text_and_validates_all_tasks(self):
        ref = dict(tokens=[1, 2], text="old")
        zh_ok = dict(tokens=[9], text="你好世界", stop_reason="eos")
        q5.evaluate("zh", zh_ok, ref)
        self.assertTrue(zh_ok["task_pass"])
        self.assertEqual(zh_ok["first_diff"], 0)
        self.assertFalse(zh_ok["text_match"])

        for bad in (
            dict(tokens=[9], text="hello", stop_reason="eos"),
            dict(tokens=[9], text="你好\ufffd", stop_reason="eos"),
            dict(tokens=[9], text="你好", stop_reason="max_new_tokens"),
        ):
            q5.evaluate("zh", bad, ref)
            self.assertFalse(bad["task_pass"])

        fenced_code = '```python\ndef square(x):\n    """sq"""\n    return x * x\n```'
        code_ok = dict(tokens=[9], text=fenced_code, stop_reason="eos")
        q5.evaluate("code", code_ok, ref)
        self.assertTrue(code_ok["task_pass"])
        self.assertTrue(code_ok["fenced"])
        self.assertEqual(code_ok["text"], fenced_code)

        self.assertTrue(q5.check_square("def square(x):\n    return x ** 2"))
        self.assertTrue(q5.check_square("def square(x):\n    y = pow(x, 2)\n    return y"))
        for bad_code in ("def square(x):\n    return x * x", "```python\ndef square(x): return x*x"):
            if bad_code.startswith("```"):
                self.assertFalse(q5.check_structured("code", bad_code))
        for bad_fn in (
            "def cube(x): return x * x",
            "def square(x, y): return x * y",
            "import os\ndef square(x): return x * x",
            "def square(x): return x + 1",
        ):
            self.assertFalse(q5.check_square(bad_fn))

        fenced_json = '```json\n{"name": "moon", "count": 3}\n```'
        json_ok = dict(tokens=[9], text=fenced_json, stop_reason="eos")
        q5.evaluate("json", json_ok, ref)
        self.assertTrue(json_ok["task_pass"])
        self.assertTrue(json_ok["fenced"])
        self.assertEqual(json_ok["text"], fenced_json)

        for bad_json in (
            '{"name": "moon", "count": 3.0}',
            '{"name": "moon", "count": true}',
            '{"name": "sun", "count": 3}',
            '```json\n{"name": "moon", "count": 3}',
            "not json",
        ):
            self.assertFalse(q5.check_structured("json", bad_json))

        for name, answer in (("math", "323"), ("block", "LUNA-27"), ("long", "雪松")):
            ok = dict(tokens=[9], text=answer, stop_reason="eos")
            q5.evaluate(name, ok, ref)
            self.assertTrue(ok["task_pass"])
            bad = dict(tokens=[9], text=answer + "!", stop_reason="eos")
            q5.evaluate(name, bad, ref)
            self.assertFalse(bad["task_pass"])

    def test_recovery_rolls_back_active_prefix_and_restores_323(self):
        tok = FakeTokenizer()
        math_ids = [100] * 12
        block_ids = [200] * 6
        frozen = {"math": math_ids, "block": block_ids}
        math_out = tok.encode("323") + [248046]
        block_out = tok.encode("LUNA-27") + [248046]

        class RecoveryModel:
            def prefill(self, prefix, state):
                state.gdn[0].buf.fill_(7.0)
                state.ple[1].buf.fill_(5.0)
                state.qsa[3].buf.fill_(3.0)
                state.qsa[3].seq_len = len(prefix)
                state.seq_len = len(prefix)

            def generate(self, prompt_ids, state, *, cancel=None, on_token=None, **kwargs):
                seq = block_out if prompt_ids == block_ids else math_out
                work = state.clone()
                work.gdn[0].buf.add_(1.0)
                work.seq_len += len(prompt_ids)
                work.qsa[3].seq_len = work.seq_len
                emitted = []
                for tid in seq:
                    if cancel is not None and cancel.is_set():
                        raise CancelledError()
                    emitted.append(tid)
                    if on_token is not None:
                        on_token(tid)
                if cancel is not None and cancel.is_set():
                    raise CancelledError()
                state._publish(work)
                return dict(tokens=emitted, stop_reason="eos", early_eos=True,
                            prefill_ms=1.0, first_token_ms=1.0,
                            decode_step_ms=[2.0] * (len(emitted) - 1),
                            decode_tok_s=500.0, ple_reads=0, read_bytes=0, forced_trace=[])

        failures = []
        rep = q5.recovery(RecoveryModel(), FakeState(), tok, frozen, failures)
        self.assertEqual(failures, [])
        self.assertTrue(rep["math_match"])
        for key in ("CancelledError", "RuntimeError"):
            self.assertEqual(rep[key]["prefix_tokens"], 8)
            self.assertEqual(len(rep[key]["emitted"]), 2)
            self.assertTrue(rep[key]["clean"])
            self.assertEqual(rep[key]["recovered"]["text"], "323")

    def test_preflight_validates_dll_hashes_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dll_dir = root / "dll"
            runs = root / "runs"
            (runs / "q3").mkdir(parents=True)
            dll_dir.mkdir()
            q5_bytes = b"fake-q5"
            q3_bytes = b"fake-q3"
            (dll_dir / "q5_bridge.dll").write_bytes(q5_bytes)
            (dll_dir / "q3_bridge.dll").write_bytes(q3_bytes)
            hashes = {"q5_bridge.dll": q5.digest(q5_bytes), "q3_bridge.dll": q5.digest(q3_bytes)}
            lock = {
                "accepted": hashes["q3_bridge.dll"],
                "control": hashes["q3_bridge.dll"],
                "rev": REV,
                "sha256": [item[-1] for item in LOCK],
                "tensors": 912,
                "reference": {"hashes": {}},
            }
            (runs / "q3/verification.json").write_text(json.dumps(lock), encoding="utf-8")
            store = SimpleNamespace(maps=[1, 2], tensors={i: i for i in range(912)},
                                    ple_config=lambda: None)
            spec = SimpleNamespace(layers=("GDN", "GDN", "GDN", "QSA") * 10, ple_indices=(1,))
            args = SimpleNamespace(binary="q5_bridge.dll", dll_dir=dll_dir, runs=runs,
                                   config_dir=root / "cfg", rehash=False)
            frozen = {"block": [1] * 128, "zh": [2] * 33}
            steps = [{"top10": [(i, 1.0) for i in range(10)]}] * 2
            (runs / "q3/reference/trace").mkdir(parents=True)
            (runs / "q1/audit/trace").mkdir(parents=True)
            (runs / "q3/reference/trace/results.jsonl").write_text(json.dumps({"steps": steps}))
            (runs / "q1/audit/trace/results.jsonl").write_text(json.dumps({"steps": steps}))

            def fake_load_trace(folder, *_):
                if "q3" in str(folder):
                    return frozen["block"], 9, [{}, {}], 0
                return frozen["zh"], 8, [{}, {}], 0

            with (patch.dict(q5.DLL_HASHES, hashes, clear=True),
                  patch.object(q5.cli, "load_metadata", return_value=(spec, FakeTokenizer())),
                  patch.object(q5, "frozen_cases", return_value=(frozen, {})),
                  patch.object(q5, "load_trace", fake_load_trace)):
                verified, *_ = q5.preflight(args, store)
                self.assertEqual(verified["status"], "PASS")
                self.assertEqual(verified["dll_sha256"], hashes)
                self.assertEqual(verified["tensors"], 912)

                (dll_dir / "q5_bridge.dll").write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    q5.preflight(args, store)
                (dll_dir / "q5_bridge.dll").write_bytes(q5_bytes)

                (dll_dir / "other.dll").write_bytes(b"other")
                bad_bin = SimpleNamespace(**vars(args))
                bad_bin.binary = "other.dll"
                with self.assertRaisesRegex(ValueError, "q5_bridge.dll"):
                    q5.preflight(bad_bin, store)

    def test_main_checks_resource_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "measure"
            args = SimpleNamespace(out=out, runs=Path(tmp) / "runs", model=Path(tmp) / "m",
                                   config_dir=Path(tmp) / "c", dll_dir=Path(tmp) / "d",
                                   binary="q5_bridge.dll", rehash=False)
            for leaked in (False, True):
                run_out = Path(tmp) / ("leaked" if leaked else "clean")
                args.out = run_out
                cpu = SimpleNamespace(arena=leaked, children=[], info=lambda: {})
                gpu = SimpleNamespace(arena=False, children=[], info=lambda: {})

                @contextmanager
                def fake_store(*a, **kw):
                    yield SimpleNamespace(leases=40)

                def fake_load(stack, store, spec, a):
                    def release():
                        store.leases = 1 if leaked else 0
                    stack.callback(release)
                    return object(), cpu, gpu

                snap_calls = iter([
                    {"torch_live": 0},   # initial
                    {"torch_live": 64},  # primed
                    {"torch_live": 128}, # resident
                    {"torch_live": 64},  # released
                ])
                with (patch.object(q5, "WeightStore", fake_store),
                      patch.object(q5, "preflight", return_value=({"status": "PASS"}, None, None, {}, {}, {})),
                      patch.object(q5.cli, "load_model", fake_load),
                      patch.object(q5, "experiment"),
                      patch.object(q5, "snapshot", lambda: next(snap_calls)),
                      patch.object(q5.torch.cuda, "set_device"),
                      patch.object(q5.torch.cuda, "synchronize"),
                      patch.object(q5.torch.cuda, "empty_cache"),
                      patch.object(q5.torch, "randn", return_value=torch.zeros(1, 1)),
                      redirect_stdout(StringIO())):
                    if leaked:
                        with self.assertRaisesRegex(ValueError, "Unreleased resources"):
                            q5.main(args)
                    else:
                        q5.main(args)
                summary = json.loads((run_out / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["status"], "FAIL" if leaked else "PASS")


class TrialScriptTests(unittest.TestCase):
    def test_q5_routing_sampling_and_exit_code_passthrough(self):
        script = SCRIPTS / "qwen4_q2_trials.ps1"
        text = script.read_text(encoding="utf-8")
        self.assertIn('"q5"', text)
        self.assertIn("scripts/qwen4_q5.py", text)
        self.assertIn("../runs/q5/$Run/measure", text)
        self.assertIn("$proc.WaitForExit(450)", text)
        self.assertIn('Export-Csv "$folder/host.csv" -Append', text)
        self.assertIn("exit $proc.ExitCode", text)
        if os.name == "nt":
            check_cmd = (
                "$errs = $null; "
                f"[System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$null, [ref]$errs) | Out-Null; "
                "if ($errs) { $errs | ForEach-Object { $_.ToString() }; exit 1 }"
            )
            proc = subprocess.run(["powershell", "-NoProfile", "-Command", check_cmd],
                                  capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
