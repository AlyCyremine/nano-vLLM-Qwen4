"""Q7-1 slot, transaction, trial routing and native lifecycle contracts."""
from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.layers.qsa import Qwen4QSA
from nanovllm.weights import q6_bridge
from scripts import qwen4_q7 as q7
from tests import test_q6_engine as q6tests

cli = q7.cli
MODEL = os.getenv("Q4_MODEL_DIR")


class LengthTests(unittest.TestCase):
    def test_policy_matrix(self):
        self.assertEqual(cli.Q7_MAX_LEN, 32768)
        for mode, policy, cap in (("q5", "static-b", 1024), ("q6", "static-b", 32768),
                                  ("q6", "static-gpu-layers", 1024), ("q6", "dynamic-cache", 1024)):
            for n in (1, 2, 1024, 1025, 2048, 8191, 8192, 8193, 16384, 32768, 32769):
                args = cli.build_parser().parse_args([
                    "--engine-mode", mode, "--expert-policy", policy, "--max-len", str(n),
                    "--cache-mib", "0" if policy == "static-b" else "64", "--ids", "1"])
                with self.subTest(mode=mode, policy=policy, n=n):
                    if 2 <= n <= cap:
                        self.assertEqual(cli.validate_args(args), [[1]])
                    else:
                        with self.assertRaisesRegex(ValueError, rf"--max-len must be in 2\.\.{cap}"):
                            cli.validate_args(args)
        cli.validate_ids([1] * 8191, 8192)
        with self.assertRaises(ValueError):
            cli.validate_ids([1] * 8192, 8192)


class SlotTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # Reuse the deterministic native-bank fixture, keeping real PLE, QSA and model methods.
        q6tests.SyntheticTests.setUp(self)
        cfg = replace(self.model.qsa[3].cfg, max_seq_len=8192, compact_index_raw=True)
        rope = Qwen4QSA.build_rope_cache(cfg, "cpu")
        self.model.qsa = {i: replace(layer, cfg=cfg, rope_cache=rope)
                          for i, layer in self.model.qsa.items()}
        self.state = self.model.new_state()

    def test_callback_and_cancel_every_tail(self):
        state = self.state
        self.model.prefill([2, 3, 4, 5], state)
        for rem in range(4):
            if rem:
                self.model.forward_chunk([3], state)
            self.assertEqual(state.seq_len, 4 + rem)
            for layer in state.qsa.values():
                layer.indexer_k_raw[rem:].fill_(17)
            before = q7.fingerprint(state)
            for error in (CancelledError, RuntimeError):
                event, seen = Event(), []

                def interrupt(token):
                    seen.append(token)
                    if len(seen) == 2:
                        if error is CancelledError:
                            event.set()
                        else:
                            raise RuntimeError("callback")

                with self.subTest(rem=rem, error=error):
                    with self.assertRaises(error):
                        self.model.generate([1] * 6, state, prefill_chunk=3, max_new_tokens=4,
                                            ignore_eos=True, cancel=event, on_token=interrupt)
                    self.assertEqual(len(seen), 2)
                    self.assertEqual(q7.fingerprint(state), before)

    def test_dirty_kv_before_cursor(self):
        self.model.forward_chunk([1, 2, 3], self.state)
        before = q7.fingerprint(self.state)

        def fail(x):
            s = self.state.qsa[3]
            self.assertEqual(s.seq_len, 3)
            self.assertTrue(s.k_cache[3:5].any() and s.v_cache[3:5].any())
            raise RuntimeError("projection")

        with patch.object(self.model.qsa[3], "proj_o", fail), self.assertRaisesRegex(
                RuntimeError, "projection"):
            self.model.forward_chunk([4, 5], self.state)
        self.assertEqual(q7.fingerprint(self.state), before)
        self.model.forward_chunk([4, 5], self.state)
        self.assertEqual(self.state.seq_len, 5)

    def test_boundary_trial_with_real_transactions(self):
        class TinyAlphabet(Alphabet):
            def encode(self, text):
                return [ord(ch) % 32 for ch in text]

        opts = SimpleNamespace(max_len=8192, prefill_chunk=256)
        group = dict(requests=[])
        trial = q7.Trial(self.model, self.state, TinyAlphabet(), opts, group)
        with patch.object(q7, "snapshot", return_value={}), \
                patch.object(torch.cuda, "reset_peak_memory_stats"):
            trial.boundary([])
        first, *rows, last = group["requests"]
        self.assertEqual(first["tokens"], last["tokens"])
        self.assertEqual([(r["case"], len(r["tokens"]), r["stop_reason"], r["task_pass"])
                          for r in rows], [("C-64", 64, "max_new_tokens", True),
                                           ("C-63", 63, "max_context", True),
                                           ("C-1", 1, "max_new_tokens", True)])
        self.assertIs(group["overflow_rejected"], True)
        self.assertEqual(group["rollback"], dict(prefix=4095, cancelled=True, callback=True))

    def test_8k_generation_and_full_slot(self):
        # Compute a common prefix once. Independent test inputs are cloned outside transactions.
        self.model.prefill([1] * 8127, self.state, prefill_chunk=256)
        layer = self.model.qsa[3]
        with patch.object(layer, "_decode_indices", wraps=layer._decode_indices) as sparse:
            for size, count, emitted, reason in ((8191, 1, 1, "max_new_tokens"),
                                                  (8128, 64, 64, "max_new_tokens"),
                                                  (8129, 64, 63, "max_context")):
                state = self.state.clone()
                with self.subTest(size=size):
                    out = self.model.generate([1] * (size - 8127), state, max_new_tokens=count,
                                              ignore_eos=True)
                    self.assertEqual((len(out["tokens"]), out["stop_reason"]), (emitted, reason))
                    self.assertEqual(state.seq_len, 8191)
                    self.model.forward_chunk([out["tokens"][-1]], state)
                    self.assertEqual(state.seq_len, 8192)
                    self.assertTrue(all(s.seq_len == 8192 for s in state.qsa.values()))
                    before = q7.fingerprint(state)
                    for method in (self.model.prefill, self.model.forward_chunk, self.model.generate):
                        with self.assertRaises(ValueError):
                            method([1], state)
                        self.assertEqual(q7.fingerprint(state), before)
            self.assertTrue(sparse.called)
        with self.assertRaises(ValueError):
            self.model.generate([1], self.state, max_context=8128)


class Alphabet:
    eos_token_ids = (248046, 248044)

    def render_chat(self, text, **options):
        return "<user>" + text + "</user>"

    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids, **options):
        return "".join(chr(i) for i in ids if i not in self.eos_token_ids)


class TrialTests(unittest.TestCase):
    def test_geometry_copy_missing_and_crossing(self):
        tok = Alphabet()
        cases = list(q7.needle_cases(tok, 8192, False))
        self.assertEqual(len(cases), 16)
        self.assertEqual(list(q7.needle_cases(tok, 8192, True)), cases[:6])
        self.assertEqual([c["crossing"] for c in cases[12:14]], [128, 2048])
        self.assertEqual([c["kind"] for c in cases[14:]], ["missing"] * 2)
        for case in cases:
            key, answer, pos = case["key"], case["expected"], case["offset"]
            text = tok.decode(case["ids"])
            self.assertEqual(len(text), 8064)
            self.assertTrue(text.startswith("<user>") and text.endswith("</user>"))
            if case["kind"] == "missing":
                self.assertEqual(answer, "NOT_FOUND")
                self.assertEqual(text.count(key), 1)
                continue
            if case["kind"] == "copy":
                self.assertRegex(answer, r"^V\d{6}, amber!\nBlue: 7\?$")
                record = f"\nBEGIN {key}\n{answer}\nEND {key}\n"
            else:
                self.assertRegex(answer, r"^V\d{6}$")
                record = f"\nAccess code for {key}: {answer}\n"
            self.assertTrue(text.startswith(record, pos))
            self.assertEqual(text.count(answer), 1)
            self.assertIn(key, text[pos + len(record):])
            if case["crossing"]:
                self.assertLess(pos, case["crossing"])
                self.assertLess(case["crossing"], pos + len(record))
            else:
                self.assertIn(pos, [round(8064 * d) for d in (.05, .5, .95)])
        with self.assertRaises(ValueError):
            q7.prompt(tok, 32)

    def test_strict_scoring(self):
        tok = Alphabet()
        opts = SimpleNamespace(max_len=8192, prefill_chunk=64)
        group = dict(requests=[])
        trial = q7.Trial(None, None, tok, opts, group)
        answer = q7.prompt(tok, 8064, kind="copy")["expected"]
        for text, stop, passed in ((answer, "eos", True), (answer + " ", "eos", False),
                                   (answer.replace("\n", " "), "eos", False),
                                   (answer, "max_new_tokens", False)):
            row = dict(text=text, stop_reason=stop, tokens=tok.encode(text), first_token_ms=1,
                       prefill_ms=1)
            with patch.object(cli, "run_request", return_value=row) as request, \
                    patch.object(q7, "snapshot", return_value={}), \
                    patch.object(torch.cuda, "reset_peak_memory_stats"):
                result = trial.request("copy", [1], expected=answer, limit=128)
                self.assertIs(result["task_pass"], passed)
                self.assertEqual(request.call_args.kwargs, dict(max_context=8192, prefill_chunk=64,
                                                                max_new_tokens=128, ignore_eos=False))

    def test_invalid_options_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "measure"
            argv = ["--model", tmp, "--dll-dir", tmp, "--out", str(out)]
            for bad in ("--stage all --max-len 4127", "--stage boundary --max-len 4127",
                        "--stage needle --max-len 2303",
                        "--stage perf --max-len 1023", "--max-len 32769", "--duration-s nan",
                        "--duration-s -1", "--threads 65", "--prefill-chunk 257", "--repeats 0",
                        "--binary q5_bridge.dll"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    q7.main(q7.build_parser().parse_args(argv + bad.split()))
                self.assertFalse(out.exists())
            out.mkdir()
            path = out / "report.json"
            path.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                q7.main(q7.build_parser().parse_args(argv))
            self.assertEqual(path.read_bytes(), b"original")

    def test_all_dispatch_after_both_reference_exits(self):
        self.check_all(8192, "PASS")
        self.check_all(4128, "PASS")
        self.check_all(4128, "FAIL")

    def check_all(self, cap, reuse_status):
        calls = []
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp).resolve()
            out = root / "measure"
            (root / "q7_ref.exe").touch()
            (root / "model-00001-of-00002.gguf").touch()
            args = q7.build_parser().parse_args([
                "--model", tmp, "--dll-dir", tmp, "--stage", "all", "--out", str(out),
                "--threads", "6", "--quick", "--prefill-chunk", "96", "--repeats", "2",
                "--duration-s", "7", "--max-len", str(cap)])

            def run(argv, **kwargs):
                exe, model, ids, dest, *params = argv
                self.assertTrue(kwargs["check"])
                self.assertEqual(exe, root / "q7_ref.exe")
                self.assertEqual(params, [str(cap), "32", "6", "248046", "248044"])
                size = len(ids.read_text().split())
                dest.mkdir()
                meta = dict(mode="B", layers_cpu=40, n_ctx=cap)
                ref = dict(prompt_len=size, tokens=[248046], stop="eos", steps=[dict(top10=[])])
                (dest / "meta.json").write_text(json.dumps(meta))
                (dest / "results.jsonl").write_text(json.dumps(ref))
                calls.append(("exit", size))

            def dispatch(args, report, spec, tok, store, stage, capacity, *params):
                if stage == "boundary":
                    params = tuple(len(c["ids"]) for c in params[0])
                calls.append((stage, capacity, *params))
                report["sessions"].append(dict(status=reuse_status if stage == "reuse" else "PASS"))

            stack.enter_context(patch.object(cli, "verify_bridge_binary", return_value=(None, "sha")))
            stack.enter_context(patch.object(cli, "load_metadata", return_value=(None, Alphabet())))
            stack.enter_context(patch.object(q7.subprocess, "run", run))
            store = stack.enter_context(patch.object(q7, "WeightStore"))
            store.return_value.__enter__.side_effect = lambda: calls.append(("store",))
            stack.enter_context(patch.object(q7, "session", dispatch))
            if reuse_status == "FAIL":
                with self.assertRaisesRegex(ValueError, "Q7 quality failure"):
                    q7.main(args)
            else:
                q7.main(args)
            self.assertEqual(calls, [("exit", 2052), ("exit", 4096), ("store",),
                                     ("boundary", cap, 2052, 4096), ("needle", cap, True),
                                     ("perf", 1024, 513, 2), ("perf", cap, 513, 2),
                                     ("perf", cap, cap - 64, 2), ("stability", cap, 7),
                                     ("reuse", cap)])
            self.assertEqual(json.loads((out / "report.json").read_bytes())["status"], reuse_status)


    @unittest.skipUnless(os.name == "nt", "Requires Windows PowerShell")
    def test_powershell_task_and_quoting(self):
        # Exercise the actual script up to Start-Process without creating a benchmark directory.
        script = r"""
function New-Item {}
function Export-Csv { process {} }
function nvidia-smi { $global:LASTEXITCODE = 0; '6000, 32, 40' }
function Get-CimInstance {
    [pscustomobject]@{AvailableMBytes=16384;CommitLimit=16GB;CommittedBytes=1GB}
}
function Start-Process {
    param($FilePath,$ArgumentList,$WorkingDirectory,$WindowStyle,[switch]$PassThru,
          $RedirectStandardOutput,$RedirectStandardError)
    [Console]::WriteLine((ConvertTo-Json -Compress -InputObject $ArgumentList))
    throw 'captured'
}
try {
    & ./scripts/qwen4_q2_trials.ps1 -Task q7 -Run q7_route_test -ExtraArgs @(
        '--stage','needle','--max-len','8192','--model','C:\test path\','--quick')
} catch { if ($_.Exception.Message -ne 'captured') { throw } else { exit 0 } }
"""
        def run(code):
            return subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", code],
                                  cwd=cli.REPO, capture_output=True, text=True, timeout=30)

        direct = r"""
function git { throw 'unexpected git fallback' }
function Test-Path($Path) { $Path -like '*/.venvs/q2-win/Scripts/python.exe' }
function Resolve-Path($Path) {
    if ($Path -like '*/.venvs/q2-win/Scripts/python.exe') { [pscustomobject]@{Path=$Path} }
    else { Microsoft.PowerShell.Management\Resolve-Path $Path }
}
"""
        proc = run(script)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        args = json.loads(proc.stdout)
        clean = run(direct + script)
        self.assertEqual(clean.returncode, 0, clean.stderr)
        direct_args = json.loads(clean.stdout)
        self.assertEqual(direct_args[:4] + direct_args[5:], args[:4] + args[5:])
        self.assertTrue(direct_args[4].replace("\\", "/").endswith('/runs/q7/q7_route_test/measure"'))
        failed = run(direct + script.replace("$global:LASTEXITCODE = 0", "$global:LASTEXITCODE = 9"))
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("No GPU data", failed.stderr)
        self.assertFalse(failed.stdout)
        self.assertEqual(args[:4], ['"-B"', '"-u"', '"scripts/qwen4_q7.py"', '"--out"'])
        self.assertTrue(args[4].replace("\\", "/").endswith('/runs/q7/q7_route_test/measure"'))
        self.assertEqual(args[5:], ['"--stage"', '"needle"', '"--max-len"', '"8192"',
                                    '"--model"', '"C:\\test path\\\\"', '"--quick"'])


@unittest.skipUnless(MODEL and os.name == "nt" and torch.cuda.is_available(), "Windows CUDA weights")
class NativeTests(unittest.TestCase):
    def test_real_8k_slot_and_release(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        path = Path(MODEL).resolve()
        dll = path.parents[2] / "runtime/b13735/win"
        spec, tok = cli.load_metadata(path.parent / "hf-metadata")
        cases = list(q7.needle_cases(tok, 8192, False))
        self.assertEqual(len(cases), 16)
        for case in cases:
            if case["kind"] != "missing":
                self.assertIn(case["expected"], tok.decode(case["ids"][case["offset"]:]))
        args = cli.build_parser().parse_args([
            "--engine-mode", "q6", "--model", MODEL, "--dll-dir", str(dll),
            "--max-len", "8192", "--prefill-chunk", "96", "--ids", "1"])
        cli.validate_args(args)
        with q7.WeightStore(path, rehash=False) as store:
            q7.q6.verify_release(q7.q6.release(store, []))
            torch.cuda.reset_peak_memory_stats()
            with ExitStack() as stack:
                plan = stack.enter_context(patch.object(q6_bridge, "plan_q6_memory",
                                                       wraps=q6_bridge.plan_q6_memory))
                resident = stack.enter_context(patch.object(q6_bridge, "Q6Resident",
                                                           wraps=q6_bridge.Q6Resident))
                model, cpu, gpu = cli.load_model(stack, store, spec, args, max_len=args.max_len)
                self.assertEqual(plan.call_count, 2)
                self.assertEqual([c.args[1] for c in plan.call_args_list], [None, gpu])
                for call in plan.call_args_list:
                    self.assertEqual(call.kwargs, dict(length=8192, max_length=32768,
                                                       prefill_chunk=96, compact_state=True, chunked_attn=True,
                                                       expert_policy="static-b", cache_mib=0))
                resident.assert_called_once()
                self.assertEqual(resident.call_args.kwargs,
                                 dict(length=8192, max_length=32768, check_memory=False))
                self.assertEqual(cli.runtime_metadata(args)["max_len"], 8192)
                self.assertIs(model.sparse_decode, True)
                self.exercise_slot(model, tok)
                peak = torch.cuda.max_memory_allocated()
                self.assertGreater(peak, 160 * 2**20)
                print(f"8K torch peak={peak} bytes", flush=True)
            self.assertEqual(store.leases, 0)
            self.assertEqual(torch.cuda.memory_allocated(), 0)
            q7.q6.verify_release(q7.q6.release(store, [cpu, gpu]))

    def exercise_slot(self, model, tok):
        state = model.new_state()
        cli.check_capacity(model, state, 8192)
        with self.assertRaises(RuntimeError):
            cli.check_capacity(model, state, 1024)
        rope = model.qsa[3]
        cos, sin = rope._cos_cache.cpu(), rope._sin_cache.cpu()
        for i, layer in model.qsa.items():
            self.assertIs(layer._cos_cache, rope._cos_cache)
            self.assertIs(layer._sin_cache, rope._sin_cache)
            self.assertIs(layer.cfg.compact_index_raw, True)
            slot = state.qsa[i]
            self.assertEqual(slot.indexer_k_raw.shape, (3, 128))
            self.assertEqual(slot.indexer_k_pooled.shape, (2048, 128))
            for tensor in (slot.k_cache, slot.v_cache):
                self.assertEqual(tensor.shape, (8192, 2, 256))
                self.assertEqual(tensor.dtype, torch.float16)
        sizes = dict(gdn=0, ple=0, qsa=0)
        sources = {v.untyped_storage().data_ptr(): name for name in sizes
                   for layer in getattr(state, name).values() for v in vars(layer).values()
                   if isinstance(v, torch.Tensor)}
        clone = torch.Tensor.clone

        def observe(tensor, *args, **kwargs):
            key = sources.get(tensor.untyped_storage().data_ptr())
            if key:
                sizes[key] += tensor.numel() * tensor.element_size()
            return clone(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "clone", observe):
            result = model.generate(tok.encode("1+1="), state, max_new_tokens=2, ignore_eos=True)
        self.assertEqual(len(result["tokens"]), 2)
        self.assertEqual(sizes, dict(gdn=30 * (32 * 128 * 128 + 8192 * 3) * 4,
                                     ple=8192 * 9 * 4, qsa=15360))
        q6tests.exact(rope._cos_cache.cpu(), cos)
        q6tests.exact(rope._sin_cache.cpu(), sin)

