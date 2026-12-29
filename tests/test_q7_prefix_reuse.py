"""Q7-3 exact-prefix, multi-turn and native replay contracts."""
from concurrent.futures import CancelledError
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from threading import Event
import unittest
from unittest.mock import patch

import torch

from tests import test_q7_engine as base

q7, cli = base.q7, base.cli


class TinyAlphabet(base.Alphabet):
    def encode(self, text):
        return [ord(c) % 32 for c in text]


class SessionTests(unittest.TestCase):
    def setUp(self):
        base.SlotTests.setUp(self)
        # Tie im_end to the fixture's EOS embedding. PLE and session still see 248046.
        lookup = self.model._store.lookup
        eos = self.model.ple.cfg.eos_token_id

        def lookup_with_end(name, ids):
            return lookup(name, [eos if token == 248046 else token for token in ids])

        self.model._store.lookup = lookup_with_end
        self.session = self.model.new_session(self.state)

    def aligned(self, ids):
        self.assertEqual(self.session.committed_ids, tuple(ids))
        self.assertEqual(self.state.seq_len, len(ids))
        for slot in self.state.qsa.values():
            self.assertEqual(slot.seq_len, len(ids))

    def miss(self, ids, reason):
        out = self.session.generate(ids, max_new_tokens=1)
        self.assertEqual(out["prefix_miss_reason"], reason)
        self.assertFalse(out["prefix_reused"])
        self.assertEqual((out["reused_tokens"], out["prefilled_tokens"]), (0, len(ids)))
        self.aligned(ids)

    def test_misses(self):
        self.miss([1, 2], "empty")
        self.miss([1, 2], "not_extended")
        self.miss([1], "not_extended")
        self.miss([2, 3], "mismatch")
        self.state.qsa[3].seq_len -= 1
        self.miss([2, 3, 4], "state_desync")
        for flag in ("chunked_attn", "sparse_decode", "fast_qsa"):
            setattr(self.model, flag, False)
            self.miss([*self.session.committed_ids, 5], "config_changed")
        self.assertEqual((self.session.misses, self.session.resets, self.session.hits), (8, 8, 0))

    def test_nonempty_slot(self):
        self.model.prefill([1, 2], self.state)
        self.session = self.model.new_session(self.state)
        self.miss([1, 2, 3], "state_desync")

    def test_shared_slot_equal_length_overwrite(self):
        a = self.session
        b = self.model.new_session(self.state)
        a.prefill([1, 2])
        version = self.state._version
        b.prefill([3, 4])
        self.assertGreater(self.state._version, version)
        a.prefill([1, 2, 5])
        self.assertEqual((a.hits, a.misses, a.reused_tokens, a.prefilled_tokens), (0, 2, 0, 5))
        self.aligned([1, 2, 5])
        fresh = self.model.new_state()
        self.model.prefill([1, 2, 5], fresh)
        self.assertEqual(q7.fingerprint(self.state), q7.fingerprint(fresh))

    def test_external_equal_length_changes(self):
        for action in ("reset", "copy_from", "replace"):
            with self.subTest(action=action):
                self.state = self.model.new_state()
                self.session = self.model.new_session(self.state)
                self.session.prefill([1, 2])
                version = self.state._version
                if action == "reset":
                    self.state.reset()
                    self.assertEqual(self.state._version, version + 1)
                    self.model.prefill([3, 4], self.state)
                    self.assertEqual(self.state._version, version + 2)
                else:
                    other = self.model.new_state()
                    self.model.new_session(other).prefill([3, 4])
                    self.assertEqual(other._version, version)
                    if action == "copy_from":
                        self.state.copy_from(other)
                        self.assertEqual(self.state._version, version + 1)
                        self.assertEqual(other._version, version)
                    else:
                        self.session.state = self.state = other
                self.miss([1, 2, 5], "state_desync")

    def assert_normal_state(self, state):
        for group in (state.gdn, state.ple, state.qsa):
            for i, layer in group.items():
                for name, value in vars(layer).items():
                    if isinstance(value, torch.Tensor):
                        self.assertFalse(value.is_inference(), (i, name))

    def test_reset_after_inference_and_partial_failure(self):
        self.check_reset_recovery(inference_slot=False)

    def test_reset_inference_allocated_slot(self):
        self.check_reset_recovery(inference_slot=True)

    def check_reset_recovery(self, *, inference_slot):
        for action in ("session", "state", "cache_failure", "layer_failure"):
            with self.subTest(action=action):
                with torch.inference_mode(inference_slot):
                    s = self.model.new_session()
                self.assert_normal_state(s.state)
                with torch.inference_mode():
                    s.prefill([1, 2])
                slot = s.state
                self.assert_normal_state(slot)
                version = slot._version
                cache = slot.qsa[3].k_cache
                if action == "cache_failure":
                    zero = torch.Tensor.zero_

                    def fail_after_row(t):
                        if t.data_ptr() == cache.data_ptr():
                            self.assertTrue(torch.is_inference_mode_enabled())
                            self.assertGreater(slot._version, version)
                            self.assertEqual(s.committed_ids, ())
                            self.assertIsNone(s._bound_version)
                            zero(t[:1])
                            raise LookupError("partial cache")
                        return zero(t)

                    with patch.object(torch.Tensor, "zero_", fail_after_row):
                        with self.assertRaisesRegex(LookupError, "partial cache"):
                            s.reset()
                    self.assertIsNone(s._bound_version)
                    self.assertEqual(s.committed_ids, ())
                elif action == "layer_failure":
                    layer = next(iter(slot.gdn.values()))
                    reset = layer.reset

                    def fail_after_layer():
                        self.assertTrue(torch.is_inference_mode_enabled())
                        self.assertGreater(slot._version, version)
                        reset()
                        raise LookupError("partial layer")

                    with patch.object(layer, "reset", fail_after_layer):
                        with self.assertRaisesRegex(LookupError, "partial layer"):
                            slot.reset()
                    self.assertNotEqual(s._bound_version, slot._version)
                elif action == "state":
                    slot.reset()
                else:
                    s.reset()
                    self.assertEqual(s.committed_ids, ())
                self.assertGreater(slot._version, version)
                fresh = self.model.new_session()
                ids = [1, 2, 3]
                logits = s.prefill(ids)
                self.assertFalse(logits.is_inference())
                self.assert_normal_state(slot)
                torch.testing.assert_close(logits, fresh.prefill(ids), atol=0, rtol=0)
                self.assertEqual((s.hits, s.misses, s.reused_tokens), (0, 2, 0))
                self.assertEqual(s.committed_ids, tuple(ids))
                self.assertEqual(q7.fingerprint(slot), q7.fingerprint(fresh.state))

    def test_reset_external_inference_cache(self):
        s = self.session
        s.prefill([1, 2])
        version = s.state._version
        layer = s.state.qsa[3]
        with torch.inference_mode():
            layer.k_cache = torch.ones_like(layer.k_cache)
        self.assertTrue(layer.k_cache.is_inference())
        s.reset()
        self.assertGreater(s.state._version, version)
        self.aligned([])
        self.assertEqual(layer.k_cache[:2].count_nonzero().item(), 0)

    def test_rollback_outside_inference(self):
        with torch.inference_mode():
            s = self.model.new_session()
            s.prefill([1, 2])
            layer = s.state.qsa[3]
            layer.k_cache = layer.k_cache.clone()
            self.assertTrue(layer.k_cache.is_inference())
        slot = s.state
        before = q7.fingerprint(slot), slot._version
        with self.assertRaisesRegex(LookupError, "abort"):
            with self.model._transaction(slot) as work:
                with torch.inference_mode():
                    self.model._run(torch.tensor([3, 4]), work, prefill_chunk=2)
                self.assertEqual(slot.qsa[3].seq_len, 4)
                raise LookupError("abort")
        self.assertFalse(slot._busy)
        self.assertEqual((q7.fingerprint(slot), slot._version), before)
        with torch.inference_mode():
            s.prefill([1, 2, 3])
        self.assertEqual(s.hits, 1)

    def test_callback_reentry_and_retry(self):
        m, slot, s = self.model, self.state, self.session
        s.prefill([1, 2])
        other = m.new_session(slot)
        before = q7.fingerprint(slot), slot._version
        ids = [1, 2, 3]
        with self.assertRaisesRegex(RuntimeError, "slot is busy"):
            s.generate(ids, max_new_tokens=2, on_token=lambda _: other.reset())
        self.assertFalse(slot._busy)
        self.aligned([1, 2])
        self.assertEqual((q7.fingerprint(slot), slot._version), before)
        control = m.new_session()
        control.prefill([1, 2])
        expected = control.generate(ids, max_new_tokens=2, ignore_eos=True)
        seen = []

        def callback(token):
            seen.append(token)
            self.assertTrue(slot._busy)
            snapshot = q7.fingerprint(slot)
            for operation in (lambda: other.prefill([5]), lambda: other.generate([5]),
                              other.reset, lambda: s.prefill(ids), lambda: m.prefill([5], slot),
                              lambda: m.forward_chunk([5], slot), lambda: m.generate([5], slot),
                              slot.reset, lambda: slot.copy_from(control.state)):
                with self.assertRaisesRegex(RuntimeError, "slot is busy"):
                    operation()
                self.assertTrue(slot._busy)
            self.assertEqual(q7.fingerprint(slot), snapshot)
            self.assertEqual(slot._version, before[1])
            self.assertEqual((other.hits, other.misses, other.resets), (0, 0, 0))

        out = s.generate(ids, max_new_tokens=2, ignore_eos=True, on_token=callback)
        self.assertFalse(slot._busy)
        self.assertTrue(out["prefix_reused"])
        self.assertEqual(seen, expected["tokens"])
        self.assertEqual(out["tokens"], expected["tokens"])
        self.aligned(ids + seen[:-1])
        self.assertEqual(q7.fingerprint(slot), q7.fingerprint(control.state))
        follow = ids + seen + [6]
        torch.testing.assert_close(s.prefill(follow), control.prefill(follow), atol=0, rtol=0)
        self.assertEqual((s.hits, s.reused_tokens), (2, 6))
        self.assertEqual(q7.fingerprint(slot), q7.fingerprint(control.state))

    def test_pending_chain(self):
        s = self.session
        s.prefill([1, 2])
        self.aligned([1, 2])
        a = s.generate([1, 2, 3], forced_tokens=[4, 5, 6], stop_token_ids=[5])
        self.assertEqual(a["tokens"], [4, 5])
        self.aligned([1, 2, 3, 4])
        b = s.generate([1, 2, 3, 4, 5, 6], forced_tokens=[7, 8])
        self.aligned(range(1, 8))
        for row, n, fed in ((a, 2, 1), (b, 4, 2)):
            self.assertTrue(row["prefix_reused"])
            self.assertIsNone(row["prefix_miss_reason"])
            self.assertEqual((row["reused_tokens"], row["prefilled_tokens"]), (n, fed))
        self.assertEqual((s.hits, s.misses, s.resets, s.reused_tokens, s.prefilled_tokens),
                         (2, 1, 1, 6, 5))

    def test_zero_and_invalid_limits(self):
        s = self.session
        for prefix in ([], [1, 2]):
            if prefix:
                s.prefill(prefix)
            before = q7.fingerprint(self.state)
            for opts, reason in ((dict(max_new_tokens=0), "max_new_tokens"),
                                 (dict(forced_tokens=[]), "forced_tokens")):
                row = s.generate(prefix + [3], **opts)
                self.assertEqual((row["tokens"], row["prefilled_tokens"], row["stop_reason"]),
                                 ([], 0, reason))
                self.assertEqual(row["prefix_reused"], bool(prefix))
                self.aligned(prefix)
                self.assertEqual(q7.fingerprint(self.state), before)
        for opts in (dict(max_context=3), dict(max_new_tokens=-1), dict(prefill_chunk=0)):
            with self.assertRaises(ValueError):
                s.generate([9, 9, 9], **opts)
        with self.assertRaises(ValueError):
            s.prefill([1] * 8193)
        self.aligned(prefix)
        self.assertEqual(q7.fingerprint(self.state), before)

    def test_rollback_and_retry(self):
        for stale in (False, True):
            for error in (CancelledError, RuntimeError):
                with self.subTest(stale=stale, error=error):
                    self.state = self.model.new_state()
                    s = self.session = self.model.new_session(self.state)
                    if stale:
                        s.prefill([9] * 16)
                    prefix = [1, 2, 3]
                    s.prefill(prefix)
                    version = self.state._version
                    before = q7.fingerprint(self.state)
                    event = Event()

                    def interrupt(token):
                        if error is CancelledError:
                            event.set()
                        else:
                            raise RuntimeError("callback")

                    ids = prefix + [4] * 6
                    with self.assertRaises(error) as caught:
                        s.generate(ids, cancel=event, on_token=interrupt, max_new_tokens=2)
                    if error is RuntimeError:
                        self.assertEqual(str(caught.exception), "callback")
                    else:
                        self.assertTrue(event.is_set())
                    self.aligned(prefix)
                    after = q7.fingerprint(self.state)
                    self.assertEqual(self.state._version, version)
                    retry = s.generate(ids, max_new_tokens=1)
                    self.assertTrue(retry["prefix_reused"])
                    self.assertEqual(retry["reused_tokens"], len(prefix))
                    self.assertEqual(self.state._version, version + 1)
                    self.aligned(ids)
                    self.assertEqual(after, before)

    def test_fast_qsa_crossing(self):
        self.assertTrue(self.model.fast_qsa)
        for invalid in (False, True):
            with self.subTest(invalid=invalid):
                s = self.session
                s.reset()
                s.prefill([1] * 2048)
                self.assertTrue(all(x._index_valid for x in self.state.qsa.values()))
                if invalid:
                    # Simulate a prefix lacking an index in one layer.
                    self.state.qsa[3]._index_valid = False
                    self.miss([1] * 2049, "index_invalid")
                else:
                    row = s.generate([1] * 2049, max_new_tokens=1)
                    self.assertEqual(row["reused_tokens"], 2048)
                    self.assertTrue(row["prefix_reused"])
                self.assertTrue(all(x._index_valid for x in self.state.qsa.values()))


    def test_precancelled_miss_preserves_last_prefix(self):
        s = self.session
        s.prefill([1, 2])
        before = q7.fingerprint(self.state)
        cancel = Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            s.generate([8, 9, 7], cancel=cancel)
        self.aligned([1, 2])
        self.assertEqual(q7.fingerprint(self.state), before)
        row = s.generate([1, 2, 3], max_new_tokens=1)
        self.assertTrue(row["prefix_reused"])
        self.assertEqual((row["reused_tokens"], row["prefilled_tokens"]), (2, 1))
        self.aligned([1, 2, 3])

    def test_failed_miss_restores_empty_slot(self):
        empty = q7.fingerprint(self.state)
        for error in (CancelledError, RuntimeError):
            with self.subTest(error=error):
                s = self.session
                s.reset()
                # Leave both complete pools and a partial group beyond the new request.
                s.prefill([1, 2] * 11)

                def abort(token):
                    raise error("interrupted")

                with self.assertRaisesRegex(error, "interrupted"):
                    s.generate([8, 9, 7] * 5, on_token=abort)
                self.aligned(())
                self.assertEqual(q7.fingerprint(self.state), empty)
                self.miss([1, 2, 3], "empty")

    def test_reuse_rejects_different_eos_with_identical_text(self):
        class AnswerAlphabet(TinyAlphabet):
            eos_token_ids = (30, 31)

            def decode(self, ids, **options):
                answers = {1: "V534286", 2: "V473612"}
                return "".join(answers[i] for i in ids if i not in self.eos_token_ids)

        # The synthetic bank emits correct answers, with a different EOS on cold replay.
        sequence = iter([1, 30, 2, 30, 2, 31])

        def head(hidden):
            logits = hidden.new_zeros(len(hidden), 32)
            logits[:, next(sequence)] = 1
            return logits

        self.bank.head_logits = head
        args = q7.build_parser().parse_args("--out unused --stage reuse --max-len 8192".split())
        report = dict(sessions=[])
        released = dict(leases=0, children=0, arenas=0, torch_live=0)
        with ExitStack() as stack:
            stack.enter_context(patch.object(cli, "load_model", return_value=(self.model, None, None)))
            stack.enter_context(patch.object(q7.q6, "release", return_value=released))
            stack.enter_context(patch.object(q7, "snapshot", return_value={}))
            for name in ("reset_peak_memory_stats", "max_memory_allocated", "synchronize"):
                stack.enter_context(patch.object(torch.cuda, name, return_value=0))
            q7.session(args, report, None, AnswerAlphabet(), None, args.stage, args.max_len)
        group, = report["sessions"]
        one, hot, cold = group["requests"]
        self.assertTrue(one["task_pass"] and hot["task_pass"])
        self.assertEqual(cold["text"], cold["expected"])
        self.assertEqual(cold["stop_reason"], "eos")
        self.assertEqual((hot["tokens"], cold["tokens"]), ([2, 30], [2, 31]))
        self.assertFalse(group["tokens_match"])
        self.assertFalse(cold["task_pass"])
        self.assertEqual(group["quality_rate"], 2 / 3)
        self.assertEqual(group["status"], "FAIL")

    def test_serve_and_capacity(self):
        args = cli.build_parser().parse_args(
            "--engine-mode q6 --reuse-prefix --multi-turn --max-len 8192 "
            "--max-new-tokens 2 --prompt a --prompt b".split())
        tok = TinyAlphabet()
        for size in (3, 8190):
            diag = StringIO()
            with redirect_stdout(StringIO()), redirect_stderr(diag):
                if size == 8190:
                    with self.assertRaisesRegex(ValueError, r"Turn 2 .*--max-len 8192"):
                        cli.serve(self.model, tok, [[1] * size], args, 0)
                else:
                    cli.serve(self.model, tok, [[1] * size], args, 0)
                    one, two = map(json.loads, diag.getvalue().splitlines())
                    self.assertFalse(one["prefix_reused"])
                    self.assertTrue(two["prefix_reused"])
                    self.assertEqual(two["reused_tokens"], size + 1)
                    self.assertEqual(two["prompt_tokens"], len(cli.followup_ids(
                        tok, [1] * size, one["tokens"], "b")))
        for ids in ([1, 2], [1, 2, 3]):
            out = cli.run_request(self.model, tok, self.state, ids, max_new_tokens=1)
            self.assertEqual(self.state.seq_len, len(ids))
            self.assertFalse({"prefix_reused", "prefix_miss_reason", "prefilled_tokens",
                              "reused_tokens"}.intersection(out))

    def test_trial_with_tiny_weights(self):
        args = q7.build_parser().parse_args("--out unused --stage reuse --max-len 8192".split())
        group = dict(requests=[])
        trial = q7.Trial(self.model, self.state, TinyAlphabet(), args, group)
        # Only system telemetry needs replacing on CPU.
        with patch.object(q7, "snapshot", return_value={}), \
                patch.object(torch.cuda, "reset_peak_memory_stats"), \
                patch.object(torch.cuda, "max_memory_allocated", return_value=0):
            trial.reuse()
        one, hot, cold = group["requests"]
        self.assertEqual([r["case"] for r in group["requests"]],
                         ["turn-1", "turn-2-hot", "turn-2-cold"])
        self.assertEqual(one["prefix_miss_reason"], "empty")
        self.assertEqual(hot["reused_tokens"], one["prompt_tokens"] + len(one["tokens"]) - 1)
        self.assertLess(hot["prefilled_tokens"], 128)
        self.assertEqual(hot["prompt_tokens"], cold["prompt_tokens"])
        self.assertEqual(hot["tokens"], cold["tokens"])
        self.assertTrue(group["tokens_match"])
        self.assertEqual(group["speedup"], cold["ttft_ms"] / hot["ttft_ms"])
        self.assertTrue(all(not row["task_pass"] for row in group["requests"]))


class ContractTests(unittest.TestCase):
    def test_followup(self):
        tok = base.Alphabet()
        previous = [3, 4]
        for reply in ([5, 248046], [5, 248044], [5, 6], []):
            for thinking in (True, False):
                with self.subTest(reply=reply, thinking=thinking):
                    text = "\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n<think>"
                    if not thinking:
                        text += "</think>"
                    for render in (cli.render_followup, cli.Qwen4Tokenizer.render_followup):
                        self.assertEqual(render("next", enable_thinking=thinking), text)
                    committed = previous + reply[:-1]
                    body = reply[:-1] if reply and reply[-1] in tok.eos_token_ids else reply
                    expected = previous + body + [248046] + tok.encode(text)
                    full = cli.followup_ids(tok, previous, reply, "next", enable_thinking=thinking)
                    self.assertEqual(full[:len(committed)], committed)
                    self.assertEqual(full, expected)

    def test_flags_and_metadata(self):
        parse = cli.build_parser().parse_args
        multi = "--engine-mode q6 --multi-turn --reuse-prefix --prompt test"
        for argv, message in (
                ("--engine-mode q5 --reuse-prefix --ids 1", "requires --engine-mode q6"),
                ("--engine-mode q6 --multi-turn --prompt test", "requires --reuse-prefix"),
                (multi + " --ids 1", "requires --prompt only"),
                (multi + " --ids-file missing", "requires --prompt only"),
                ("--engine-mode q6 --reuse-prefix --multi-turn", "requires --prompt only"),
                (multi + " --max-len 32769", "32768")):
            with self.subTest(argv=argv), self.assertRaisesRegex(ValueError, message):
                cli.validate_args(parse(argv.split()))
        for mode in ("q5", "q6"):
            args = parse(["--engine-mode", mode, "--ids", "1"])
            self.assertEqual(cli.validate_args(args), [[1]])
            meta = cli.runtime_metadata(args)
            self.assertEqual(set(meta), set("engine_mode binary dll_sha256 expert_policy cache_mib "
                                           "threads prefill_chunk dll_path git_commit git_dirty fast_qsa".split()))
            del args.reuse_prefix, args.multi_turn
            self.assertEqual(cli.runtime_metadata(args), meta)
        args = parse((multi + " --max-len 32768").split())
        self.assertEqual(cli.validate_args(args), [])
        meta = cli.runtime_metadata(args)
        self.assertTrue(meta["multi_turn"] and meta["reuse_prefix"])
        self.assertEqual(meta["max_len"], 32768)

    def test_reuse_limits(self):
        for cap in (2560, 2561, 32768, 32769):
            args = q7.build_parser().parse_args([
                "--stage", "reuse", "--max-len", str(cap), "--out", ".",
                "--model", ".", "--dll-dir", "."])
            with self.subTest(cap=cap):
                if cap in (2561, 32768):
                    # Existing output must be rejected only after capacity validation.
                    with self.assertRaises(FileExistsError):
                        q7.main(args)
                else:
                    with self.assertRaisesRegex(ValueError, r"--max-len in 2561\.\.32768"):
                        q7.main(args)


@unittest.skipUnless(base.MODEL and os.name == "nt" and torch.cuda.is_available(),
                     "Windows CUDA weights")
class NativeTests(unittest.TestCase):
    def test_two_needles_and_release(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        path = Path(base.MODEL).resolve()
        dll = os.getenv("Q4_RUNTIME_DIR") or str(path.parents[2] / "runtime/b13735/win")
        spec, tok = cli.load_metadata(path.parent / "hf-metadata")
        args = cli.build_parser().parse_args([
            "--engine-mode", "q6", "--model", str(path), "--dll-dir", dll,
            "--max-len", "4096", "--reuse-prefix", "--ids", "1"])
        cli.validate_args(args)
        with q7.WeightStore(path, rehash=False) as store:
            q7.q6.verify_release(q7.q6.release(store, []))
            with ExitStack() as stack:
                model, cpu, gpu = cli.load_model(stack, store, spec, args, max_len=args.max_len)
                self.exercise(model, tok, args)
            self.assertEqual(store.leases, 0)
            self.assertEqual(torch.cuda.memory_allocated(), 0)
            q7.q6.verify_release(q7.q6.release(store, [cpu, gpu]))

    def exercise(self, model, tok, args):
        group = dict(requests=[])
        inputs = []

        class RecordingTrial(q7.Trial):
            def request(self, name, ids, **kwargs):
                inputs.append(tuple(ids))
                return super().request(name, ids, **kwargs)

        RecordingTrial(model, model.new_state(), tok, args, group).reuse()
        one, hot, cold = group["requests"]
        print(f"reuse {one['text']!r}, {hot['text']!r}, {cold['text']!r}, "
              f"reused={hot['reused_tokens']} fed={hot['prefilled_tokens']} "
              f"TTFT={hot['ttft_ms']:.2f}/{cold['ttft_ms']:.2f} ms "
              f"speedup={group['speedup']:.2f}x", flush=True)
        self.assertEqual(len(inputs[0]), 3584)
        self.assertEqual(inputs[1], inputs[2])
        self.assertNotEqual(one["expected"], hot["expected"])
        for row in (one, hot, cold):
            self.assertIn(row["expected"], tok.decode(list(inputs[0])))
            self.assertEqual(row["text"], row["expected"])
            self.assertTrue(row["task_pass"])
        self.assertFalse(one["prefix_reused"])
        self.assertTrue(hot["prefix_reused"])
        self.assertGreater(hot["reused_tokens"], 3000)
        self.assertLess(hot["prefilled_tokens"], 128)
        self.assertNotIn("prefix_reused", cold)
        self.assertEqual(hot["tokens"], cold["tokens"])
        self.assertGreater(group["speedup"], 5)

