"""Q6 harness contracts. Only model execution, GPU telemetry and clocks are simulated."""
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
from copy import copy
import ctypes
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qwen4_q6 as q6
from qwen4_q6 import cli

CASES = ("zh", "code", "math", "json", "block", "long")
LENGTHS = (32, 128, 513, 960)
ZERO = dict(leases=0, children=0, arenas=0, torch_live=0)


def parse(options=""):
    return q6.build_parser().parse_args(["--out", "unused", *options.split()])


class ValidationTests(unittest.TestCase):
    def test_e2_selection_dimensions(self):
        def group(name, total, ttft, speed, *, quality=True, repeat=True):
            return dict(status="PASS", config=dict(name=name),
                        requests=[dict(phase="measure", tokens=[n] * 64, task_pass=True)
                                  for n in (1, 1 if repeat else 2)] +
                                 [dict(phase="quality", task_pass=quality)],
                        summary=dict(total_ms=dict(median=total), ttft_ms=dict(median=ttft),
                                     decode_tok_s=dict(median=speed)))

        groups = [group("bad quality", 1, 1, 60, quality=False),
                  group("drift", 2, 1, 50, repeat=False),
                  group("slow total", 4, 1, 40), group("slow first", 3, 3, 30),
                  group("slow decode", 3, 2, 10), group("best", 3, 2, 20)]
        self.assertEqual(q6.select_e2_winner(groups), (dict(name="best"), dict(name="drift")))
        with self.assertRaisesRegex(ValueError, "No valid E2 policy"):
            q6.select_e2_winner(groups[:1])

    def test_e2_historical_selection(self):
        relative = Path("runs/q6/accepted_1229_all/measure/summary.json")
        path = ROOT / relative
        if not path.is_file():
            path = q6.q5.deployment() / relative
        if not path.is_file():
            self.skipTest("Historical E2 report unavailable")
        groups = json.loads(path.read_text(encoding="utf-8"))["stages"]["e2"]
        winner, fastest = q6.select_e2_winner(groups)
        self.assertEqual((winner["expert_policy"], winner["cache_mib"]), ("static-gpu-layers", 1536))
        self.assertEqual((fastest["expert_policy"], fastest["cache_mib"]), ("dynamic-cache", 1536))
        for config, expected in ((winner, 1), (fastest, 5)):
            group, = [g for g in groups if g["config"] == config]
            outputs = {tuple(r["tokens"]) for r in group["requests"] if r["phase"] == "measure"}
            self.assertEqual(len(outputs), expected)

    def test_parser_and_bounds(self):
        args = parse()
        self.assertEqual((args.stage, args.repeats, args.duration_s, args.include_stability),
                         ("all", 5, 900, False))
        for stage in ("profile", "e2", "e3", "e4", "stability", "all"):
            q6.validate(parse("--stage " + stage))
        for options in ("--threads 1 --prefill-chunk 1 --repeats 1 --duration-s 0.01",
                        "--threads 64 --prefill-chunk 256 --include-stability",
                        "--policy dynamic-cache --cache-mib 1",
                        "--policy static-gpu-layers --cache-mib 2048"):
            q6.validate(parse(options))
        for options in ("--threads 0", "--threads 65", "--prefill-chunk 0", "--prefill-chunk 257",
                        "--repeats 0", "--repeats -1", "--duration-s 0", "--duration-s -1",
                        "--duration-s nan", "--duration-s inf", "--duration-s=-inf",
                        "--cache-mib 1", "--policy dynamic-cache",
                        "--policy dynamic-cache --cache-mib -1",
                        "--policy static-gpu-layers --cache-mib 2049",
                        "--stage e2 --include-stability"):
            with self.subTest(options=options), self.assertRaises(ValueError):
                q6.validate(parse(options))
        with redirect_stderr(StringIO()):
            for argv in ([], ["--out", "x", "--stage", "bad"], ["--out", "x", "--policy", "bad"],
                         ["--out", "x", "--thr", "4"], ["--out", "x", "--threads", "1.5"]):
                with self.assertRaises(SystemExit) as error:
                    q6.build_parser().parse_args(argv)
                self.assertEqual(error.exception.code, 2)

    def test_cli_threads_and_chunk_limits(self):
        for engine, limit in (("q5", 128), ("q6", 256)):
            for threads in (-1, 0, 1, 64, 65):
                args = cli.build_parser().parse_args(["--engine-mode", engine, "--prompt", "hello",
                                                      "--threads", str(threads)])
                args.prefill_chunk = limit
                if 1 <= threads <= 64:
                    cli.validate_args(args)
                    args.prefill_chunk += 1
                    with self.assertRaisesRegex(ValueError, "prefill-chunk"):
                        cli.validate_args(args)
                else:
                    with self.assertRaisesRegex(ValueError, "1..64"):
                        cli.validate_args(args)

    def test_protect_nonempty_directory_and_creation_race(self):
        with TemporaryDirectory() as tmp:
            args = parse()
            args.out = Path(tmp)
            summary = args.out / "summary.json"
            summary.write_bytes(b"previous")
            with self.assertRaisesRegex(ValueError, "Nonempty"):
                q6.main(args)
            self.assertEqual(summary.read_bytes(), b"previous")
            # Simulate another writer appearing after the directory check.
            args.runs = args.out / "runs"
            with patch.object(Path, "iterdir", return_value=iter(())):
                with self.assertRaises(FileExistsError):
                    q6.main(args)
            self.assertEqual(summary.read_bytes(), b"previous")

    def test_release_rejects_each_live_resource(self):
        q6.verify_release(ZERO)
        for key in ZERO:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Unreleased"):
                q6.verify_release({**ZERO, key: 1})

    def test_statistics_and_drift(self):
        def row(case, value):
            return dict(case=case, total_ms=value, ttft_ms=value, first_text_ms=None,
                        prefill_ms=value, prefill_tok_s=value, decode_tok_s=value)

        rows = [row("zh", v) for v in (8, 1, 6, 2)]
        rows[0]["decode_tok_s"] = None
        result = q6.summarize(rows)
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["ttft_ms"], dict(median=4, slowest=8))
        self.assertEqual(result["prefill_tok_s"], dict(median=4, slowest=1))
        self.assertEqual(result["decode_tok_s"], dict(median=2, slowest=1))
        self.assertNotIn("first_text_ms", result)
        self.assertEqual(q6.summarize([]), {"count": 0})
        totals = q6.moe_totals([dict(hits=1, misses=1), dict(hits=0, misses=8)])
        self.assertEqual(totals, dict(hits=1, misses=9, hit_rate=0.1))
        self.assertIsNone(q6.moe_totals([dict(hits=0, misses=0)])["hit_rate"])

        rows = [row("zh", v) for v in (999, 1, 3, 90, 90, 90, 90, 2, 6)]
        rows[2:2] = [row("math", 10), row("math", 11)]
        drift = q6.drift(rows)
        self.assertEqual(set(drift), {"zh"})
        self.assertEqual(drift["zh"]["first"]["count"], 2)
        self.assertEqual(drift["zh"]["last"]["count"], 2)
        self.assertEqual(drift["zh"]["change_pct"]["total_ms"], 100)
        self.assertNotIn("first_text_ms", drift["zh"]["change_pct"])


class Backend:
    def __init__(self):
        self.children = {1}
        self.arena = True

    def info(self):
        return {"peak": 123}

    def close(self):
        self.children.clear()
        self.arena = False


class SyntheticModel:
    """Provide deterministic generation and event inputs to the real CLI and harness."""
    def __init__(self, test, opts):
        self.test = test
        self.opts = opts
        self.gpu_layers = ()
        self.gpu_expert_bytes = self.expert_slots = 0
        self.bank = SimpleNamespace(gdn_moe_layer=self.layer, qsa_post_moe_layer=self.layer)
        self.calls = 0
        if opts.engine_mode == "q5":
            self.blocks = []
            self.embed_fn = self.head_mix_fn = self.lm_head_fn = lambda: None

    def new_state(self):
        return SimpleNamespace(reset=lambda: None)

    def layer(self):
        return None, dict(hits=3, misses=1, calls=1)

    def prefill(self, ids, state, *, profile):
        assert profile and len(ids) == 128
        self.calls += 1
        timings = dict(total_ms=(90, 10, 20)[self.calls - 1], moe_stats=[self.layer()[1]],
                       ple_reads=2, read_bytes=128)
        if self.opts.engine_mode == "q5":
            self.embed_fn()
            self.head_mix_fn()
            self.lm_head_fn()
            timings.update(embed_ms=8, head_mix_ms=4, lm_head_ms=3)
        else:
            timings.update(gdn_moe_ms=8, qsa_attn_ms=5)
        self.test.now += 0.025
        return torch.tensor([0, 1]), timings

    def generate(self, ids, state, *, ignore_eos, prefill_chunk, **kwargs):
        self.calls += 1
        test, opts = self.test, self.opts
        name = test.names[tuple(ids)]
        test.now += 1
        if opts.expert_policy == test.oom_policy and opts.cache_mib == 512:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        if opts.expert_policy == test.broken_policy and opts.cache_mib == 512:
            raise RuntimeError("unexpected bridge error")
        self.bank.gdn_moe_layer()
        self.bank.qsa_post_moe_layer()
        if ignore_eos:
            tokens = [18] * (63 if test.short(opts) else 64)
            if self.calls == 4 and test.drift(opts):
                tokens[-1] = 19
        else:
            tokens = test.refs[name]["tokens"]
            if name == test.wrong:
                tokens = [18, 18]
        speed = {6: 20, 8: 10, 12: 30}[opts.threads]
        if opts.cache_mib == 1024:
            speed += 5
        if self.calls == 1:
            speed = 1
        elif self.calls == 2:
            speed = 100
        elif self.calls == 4:
            speed -= 2
        elif self.calls == 10 and name == 128:
            speed -= 2
        first = {64: 30, 128: 20, 256: 10}[prefill_chunk]
        return dict(tokens=tokens, stop_reason="max_new_tokens" if ignore_eos else "eos",
                    prefill_ms=5, first_token_ms=first, decode_step_ms=[1000 / speed],
                    decode_tok_s=float("nan") if test.nonfinite else speed)


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Read only the pinned GGUF headers and map the files read-only. No inference.
        args = parse()
        root = q6.q5.deployment()
        args.runs = root / "runs"
        args.model = Path(os.environ["Q4_MODEL_DIR"]) if "Q4_MODEL_DIR" in os.environ else None
        cli.resolve_paths(args, root)
        cls.paths = args
        cls.store = q6.WeightStore(args.model, rehash=False)
        cls.addClassCleanup(cls.store.close)
        cls.metadata = {}
        cls.template = q6.Benchmark(args, cls.store, cls.metadata)
        cls.refs = cls.template.refs
        cls.names = {tuple(ids): name for name, ids in cls.template.prompts.items()}

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(StringIO()))
        self.now = 0
        self.oom_policy = self.broken_policy = self.wrong = None
        self.short = lambda opts: False
        self.drift = lambda opts: False
        self.nonfinite = False
        self.free = 16 * 1024 * q6.MIB
        self.args = parse("--repeats 2")
        self.args.dll_dir = self.paths.dll_dir
        self.report = {"stages": {}}
        self.stages = self.report["stages"]
        self.stack.enter_context(patch.object(q6, "perf_counter", lambda: self.now))
        self.stack.enter_context(patch.object(q6, "snapshot", self.snapshot))
        self.stack.enter_context(patch.object(cli, "load_model", self.load_model))
        for name in ("synchronize", "empty_cache", "reset_peak_memory_stats", "set_device",
                     "max_memory_allocated", "max_memory_reserved"):
            self.stack.enter_context(patch.object(torch.cuda, name, return_value=0))
        self.stack.enter_context(patch.object(torch, "manual_seed"))
        self.stack.enter_context(patch.object(torch, "set_num_threads"))
        self.stack.enter_context(patch.object(torch.cuda, "get_device_name", return_value="test"))
        self.stack.enter_context(patch.object(q6, "command", return_value="test"))
        self.stack.enter_context(patch.object(q6, "WeightStore", return_value=nullcontext(self.store)))
        self.stack.enter_context(patch.object(q6, "sample", self.sample))
        # Reuse the actual preflight data across cases to avoid repeatedly loading the tokenizer.
        self.bench = copy(self.template)
        self.bench.args = self.args
        self.bench.report = self.report
        self.bench.events = type(self.template.events)(list)
        self.bench.stats = []

    def snapshot(self):
        return dict(free=self.free, host=16 * 1024 * q6.MIB, commit=16 * 1024 * q6.MIB,
                    torch_live=0, working_set=100)

    def sample(self, started):
        return dict(working_set=100, vram_used=200, page_faults=int(self.now))

    def load_model(self, stack, store, spec, opts, *, threads):
        self.assertEqual(threads, opts.threads)
        self.assertEqual(store.leases, 0)
        store.leases = 40
        stack.callback(setattr, store, "leases", 0)
        cpu, gpu = Backend(), Backend()
        stack.callback(cpu.close)
        stack.callback(gpu.close)
        return SyntheticModel(self, opts), cpu, gpu

    def assert_released(self, group):
        self.assertEqual({k: group["released"][k] for k in ZERO}, ZERO)

    def test_pinned_preflight(self):
        self.assertEqual(set(self.metadata["dll_sha256"]),
                         {"q3_bridge.dll", "q5_bridge.dll", "q6_bridge.dll"})
        self.assertEqual(set(self.refs), set(CASES))
        self.assertEqual({n: self.metadata["input_lengths"][n] for n in LENGTHS},
                         {n: n for n in LENGTHS})

    def test_reject_tampered_bridges_and_lock(self):
        original = Path.read_bytes
        for filename in ("q3_bridge.dll", "q5_bridge.dll", "q6_bridge.dll", "verification.json"):
            def read(path):
                data = original(path)
                if path.name != filename:
                    return data
                if filename.endswith(".dll"):
                    return data + b"!"
                return json.dumps(dict(json.loads(data), tensors=911)).encode()

            message = "SHA-256" if filename.endswith(".dll") else "model lock"
            with self.subTest(filename=filename), patch.object(Path, "read_bytes", read):
                with self.assertRaisesRegex(ValueError, message):
                    q6.preflight(self.paths, self.store, {})

    def test_profile_separates_events_and_wall(self):
        class Event:
            def __init__(self, *, enable_timing):
                assert enable_timing

            def record(self):
                pass

            def elapsed_time(self, end):
                return 2

        with patch.object(torch.cuda, "Event", Event):
            self.bench.profile()
        groups = self.stages["profile"]
        self.assertEqual([(g["config"]["engine_mode"], g["config"]["no_fast_qsa"])
                          for g in groups], [("q5", True), ("q6", True), ("q6", False)])
        for group in groups:
            self.assert_released(group)
            self.assertEqual(group["hot_median_ms"], 15)
            self.assertEqual([r["phase"] for r in group["requests"]], ["cold", "hot", "hot"])
            for row in group["requests"]:
                self.assertAlmostEqual(row["wall_ms"], 25)
                self.assertEqual(row["moe"]["hit_rate"], 0.75)
                self.assertEqual(row["top1"], 1)
                if group["config"]["engine_mode"] == "q5":
                    self.assertEqual(row["cuda_ms"], dict(embed_fn_ms=2, head_mix_fn_ms=2,
                                                          lm_head_fn_ms=2))
                    self.assertEqual(row["q5_wall_ms"], dict(embed_ms=8, head_mix_ms=4, lm_head_ms=3))
                else:
                    self.assertEqual(row["cuda_ms"], dict(gdn_moe_ms=8, qsa_attn_ms=5))
                    self.assertIsNone(row["q5_wall_ms"])

    def test_e2_fixed_failure_and_decode_leader(self):
        self.short = lambda opts: opts.expert_policy == "static-gpu-layers" and opts.cache_mib == 1024
        self.drift = lambda opts: opts.expert_policy == "dynamic-cache" and opts.cache_mib == 1024
        winner = self.bench.e2()
        groups = self.stages["e2"]
        self.assertEqual(groups[2]["status"], "FAIL")
        self.assertTrue(all(r["task_pass"] == (r["phase"] == "quality")
                            for r in groups[2]["requests"]))
        self.assertEqual(groups[5]["status"], "PASS")
        self.assertEqual(winner, groups[0]["config"])
        self.assertEqual(self.report["e2_winner"], winner)
        self.assertEqual(self.report["e2_fastest_decode"], groups[5]["config"])

    def test_e2_oom_isolation_and_statistics(self):
        self.oom_policy = "dynamic-cache"
        winner = self.bench.e2()
        groups = self.stages["e2"]
        expected = [("static-b", 0)] + [(policy, size)
                                        for policy in ("static-gpu-layers", "dynamic-cache")
                                        for size in (512, 1024, 1536)]
        self.assertEqual([(g["config"]["expert_policy"], g["config"]["cache_mib"])
                          for g in groups], expected)
        for group in groups:
            self.assert_released(group)
            if group is groups[4]:
                self.assertEqual(group["status"], "FAIL")
                self.assertIn("CUDA out of memory", group["error"])
                continue
            self.assertEqual(group["status"], "PASS")
            self.assertEqual([r["phase"] for r in group["requests"]],
                             ["cold", "warmup", "measure", "measure", "quality", "quality"])
            summary = group["summary"]
            speed = 15 if group["config"]["cache_mib"] == 1024 else 10
            self.assertEqual(summary["decode_tok_s"], dict(median=speed - 1, slowest=speed - 2))
            self.assertEqual(summary["moe"]["calls"], 4)
            self.assertEqual(summary["moe"]["hit_rate"], 0.75)
        self.assertEqual(winner, groups[2]["config"])
        self.assertEqual(self.report["e2_winner"], winner)

    def test_e2_memory_plan_rejection_and_all_failed(self):
        self.free = 0
        self.wrong = "math"
        with self.assertRaisesRegex(ValueError, "No valid E2"):
            self.bench.e2()
        groups = self.stages["e2"]
        self.assertEqual(len(groups), 7)
        for group in groups:
            self.assert_released(group)
            self.assertEqual(group["status"], "FAIL")
        for group in groups[1:]:
            self.assertIn("MemoryError: CUDA", group["error"])
            self.assertEqual(group["requests"], [])

    def test_e2_unexpected_error_must_propagate(self):
        self.broken_policy = "dynamic-cache"
        with self.assertRaisesRegex(RuntimeError, "unexpected bridge error"):
            self.bench.e2()

    def test_e2_load_oom_continues_to_next_budget(self):
        load = self.load_model

        def fail_one_load(stack, store, spec, opts, *, threads):
            if opts.expert_policy == "static-gpu-layers" and opts.cache_mib == 512:
                raise torch.cuda.OutOfMemoryError("CUDA load out of memory")
            return load(stack, store, spec, opts, threads=threads)

        with patch.object(cli, "load_model", fail_one_load):
            winner = self.bench.e2()
        groups = self.stages["e2"]
        self.assertEqual(len(groups), 7)
        self.assertEqual(groups[1]["status"], "FAIL")
        self.assertIn("CUDA load out of memory", groups[1]["error"])
        self.assert_released(groups[1])
        self.assertEqual(groups[2]["status"], "PASS")
        self.assertEqual(winner, groups[2]["config"])

    def test_e3_single_factor_sweeps(self):
        selected = q6.config("dynamic-cache", 1024)
        winner = self.bench.e3(selected)
        threads = self.stages["e3_threads"]
        chunks = self.stages["e3_chunks"]
        self.assertEqual([g["config"] for g in threads],
                         [{**selected, "threads": n} for n in (6, 8, 12)])
        self.assertEqual([g["config"] for g in chunks],
                         [{**selected, "threads": 12, "prefill_chunk": n} for n in (64, 128, 256)])
        for group in threads + chunks:
            self.assert_released(group)
            self.assertEqual(group["status"], "PASS")
        for group in chunks:
            self.assertEqual(set(group["summary"]), {513, 960})
            self.assertEqual([r["case"] for r in group["requests"]], [513] * 4 + [960] * 4)
        self.assertEqual(winner, chunks[-1]["config"])
        self.assertEqual(self.report["e3_winner"], winner)

    def test_e3_excludes_failed_thread_candidate(self):
        self.short = lambda opts: opts.threads == 12
        winner = self.bench.e3(q6.config())
        self.assertEqual(self.stages["e3_threads"][-1]["status"], "FAIL")
        self.assertEqual(winner["threads"], 6)

    def test_e3_excludes_failed_chunk_candidate(self):
        self.short = lambda opts: opts.prefill_chunk == 256
        winner = self.bench.e3(q6.config())
        self.assertEqual(self.stages["e3_chunks"][-1]["status"], "FAIL")
        self.assertEqual(winner["prefill_chunk"], 128)

    def test_e4_frozen_quality_reference_and_lengths(self):
        selected = q6.config(threads=12, chunk=256)
        self.bench.e4(selected)
        baseline, candidate = self.stages["e4"]
        self.assertEqual(baseline["config"]["engine_mode"], "q5")
        self.assertEqual(candidate["config"], selected)
        for group in (baseline, candidate):
            self.assert_released(group)
            self.assertEqual(group["status"], "PASS")
            self.assertEqual(group["quality_passed"], 6)
            rows = group["requests"]
            self.assertEqual([r["case"] for r in rows], [*CASES, *LENGTHS])
            for row in rows[:6]:
                self.assertTrue(row["task_pass"])
                self.assertTrue(row["text_match"])
                self.assertIsNone(row["first_diff"])
            for row in rows[6:]:
                self.assertEqual(row["phase"], "length")
                self.assertEqual(row["prompt_tokens"], row["case"])
                self.assertEqual(len(row["tokens"]), 64)
                self.assertEqual(row["prefill_tok_s"], row["case"] * 200)
        reference = self.report["llama_static_b"]
        self.assertEqual(set(reference), set(CASES))
        for name, ref in self.refs.items():
            self.assertEqual(reference[name]["ttft_ms"], ref["first_s"] * 1000)
            self.assertEqual(reference[name]["total_ms"], ref["total_s"] * 1000)
            self.assertAlmostEqual(reference[name]["decode_tok_s"],
                                   (len(ref["tokens"]) - 1) / (ref["total_s"] - ref["first_s"]))
        comparison = self.report["e4_comparison"]
        self.assertEqual(set(comparison), set(CASES + LENGTHS))
        self.assertEqual(comparison[960], dict(first_diff=None, ttft_ratio=0.5, decode_ratio=3))

    def test_stability_cycles_and_drift_without_waiting(self):
        self.args.duration_s = 18
        self.bench.stability(q6.config())
        group, = self.stages["stability"]
        self.assert_released(group)
        self.assertEqual(group["status"], "PASS")
        self.assertEqual(group["pass_rate"], 1)
        self.assertFalse(group["full_duration"])
        self.assertEqual(group["elapsed_s"], 18)
        self.assertEqual(group["peak"]["page_faults"], 18)
        sequence = ["math", "block", "zh", 128, 513, 960]
        self.assertEqual([row["case"] for row in group["requests"]], sequence * 3)
        self.assertEqual(set(group["drift"]), set(sequence))
        self.assertEqual(group["drift"][128]["change_pct"]["decode_tok_s"], 25)
        self.assertEqual(group["drift"]["math"]["first"]["decode_tok_s"]["median"], 10)
        for i, row in enumerate(group["requests"]):
            self.assertEqual((row["start_s"], row["end_s"]), (i, i + 1))
            self.assertTrue(row["task_pass"])

    def run_main(self, options):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        args = parse(options)
        args.out = Path(tmp.name)
        args.runs, args.model = self.paths.runs, self.paths.model
        self.summary = args.out / "summary.json"
        q6.main(args)

    def read_report(self):
        def reject(value):
            self.fail(f"Non-finite JSON token: {value}")
        return json.loads(self.summary.read_bytes(), parse_constant=reject)

    def test_main_stability_failure_is_reported(self):
        self.wrong = "math"
        with self.assertRaisesRegex(ValueError, "Failed stages.*stability"):
            self.run_main("--stage stability --duration-s 6")
        report = self.read_report()
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["failed_stages"], ["stability"])
        self.assert_released(report)
        group, = report["stages"]["stability"]
        self.assert_released(group)
        self.assertEqual(group["pass_rate"], 5 / 6)
        self.assertFalse(group["requests"][0]["task_pass"])

    def test_main_e2_partial_strict_json(self):
        self.oom_policy = "dynamic-cache"
        self.run_main("--stage e2 --repeats 2")
        report = self.read_report()
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(report["failed_stages"], ["e2"])
        self.assert_released(report)

    def test_main_e4_success_strict_json(self):
        self.run_main("--stage e4 --threads 12 --prefill-chunk 256")
        report = self.read_report()
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["failed_stages"], [])
        self.assertEqual(set(report["stages"]), {"e4"})
        self.assertEqual(report["stages"]["e4"][1]["config"]["prefill_chunk"], 256)
        self.assertEqual(set(report["e4_comparison"]), set(CASES) | set(map(str, LENGTHS)))
        self.assert_released(report)

    def test_main_rejects_nonfinite_metrics(self):
        self.nonfinite = True
        with self.assertRaisesRegex(ValueError, "Out of range float"):
            self.run_main("--stage stability --duration-s 1")
        self.assertNotIn(b"NaN", self.summary.read_bytes())


@unittest.skipUnless(os.name == "nt", "Windows PowerShell and Windows argv required")
class TrialScriptTests(unittest.TestCase):
    script = ROOT / "scripts/qwen4_q2_trials.ps1"

    def powershell(self, code, **env):
        proc = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", code],
                              env={**os.environ, "TRIAL": str(self.script), **env},
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return proc.stdout

    def test_powershell_syntax(self):
        self.powershell(r"""
            $errors = $null
            [System.Management.Automation.Language.Parser]::ParseFile(
                $env:TRIAL, [ref]$null, [ref]$errors) | Out-Null
            if ($errors) { $errors | Out-String | Write-Output; exit 1 }
        """)

    def test_routing_and_windows_argument_roundtrip(self):
        # Run the real script with simulated host telemetry and a captured process launch.
        output = self.powershell(r"""
            $ErrorActionPreference = 'Stop'
            function Test-Path { return $false }
            function New-Item { param($ItemType, $Path) }
            function Export-Csv { param($Path, [switch]$Append) }
            function Get-Content { param($Path, $Tail) }
            function Resolve-Path {
                param($Path)
                if ($Path -like '*python.exe') { return @{Path=$Path} }
                Microsoft.PowerShell.Management\Resolve-Path $Path
            }
            function git {
                $global:LASTEXITCODE = 0
                'C:/Test Deployment/Repo With Spaces/.git'
            }
            function nvidia-smi {
                $global:LASTEXITCODE = 0
                '6000, 1000, 40'
            }
            function Get-CimInstance {
                @{AvailableMBytes=16000; CommitLimit=32GB; CommittedBytes=1GB; PagesInputPersec=0}
            }
            function Start-Process {
                param($FilePath, $ArgumentList, $WorkingDirectory, $WindowStyle, [switch]$PassThru,
                      $RedirectStandardOutput, $RedirectStandardError)
                @{python=$FilePath; cwd=$WorkingDirectory; args=($ArgumentList -join ' ');
                  log=$RedirectStandardOutput} | ConvertTo-Json -Compress | Write-Host
                $p = [pscustomobject]@{ExitCode=0; HasExited=$true}
                $p | Add-Member ScriptMethod WaitForExit { if ($args.Count) { return $true } }
                $p | Add-Member ScriptMethod Dispose {}
                $p
            }
            foreach ($task in 'q2','q3','q4','q5','q6') {
                $extra = @('--stage','profile','--model','C:\My Models\A\','--dll-dir','C:\DLL Files')
                & $env:TRIAL -Task $task -Run probe -ExtraArgs $extra -HeaderOnly
            }
        """)
        launches = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(len(launches), 5)
        for task, launch in zip(("q2", "q3", "q4", "q5", "q6"), launches):
            with self.subTest(task=task):
                root = ROOT.parent if task in ("q2", "q3") else Path("C:/Test Deployment")
                folder = root / "runs" / task / "probe"
                self.assertEqual(Path(launch["cwd"]), ROOT)
                self.assertEqual(Path(launch["python"]), root / ".venvs/q2-win/Scripts/python.exe")
                self.assertEqual(Path(launch["log"]), folder / "run.log")
                args = self.windows_argv(launch["args"])
                self.assertEqual(args[:4], ["-B", "-u", f"scripts/qwen4_{task}.py", "--out"])
                self.assertEqual((ROOT / args[4]).resolve(), folder / "measure")
                extras = {"q2": ["--header-only"], "q3": ["--task", "q3"],
                          "q6": ["--stage", "profile", "--model", "C:\\My Models\\A\\",
                                 "--dll-dir", "C:\\DLL Files"]}
                self.assertEqual(args[5:], extras.get(task, []))

    def windows_argv(self, line):
        parse_line = ctypes.windll.shell32.CommandLineToArgvW
        parse_line.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
        parse_line.restype = ctypes.POINTER(ctypes.c_wchar_p)
        count = ctypes.c_int()
        argv = parse_line("python.exe " + line, ctypes.byref(count))
        self.assertTrue(argv)
        try:
            return argv[1:count.value]
        finally:
            ctypes.windll.kernel32.LocalFree(ctypes.cast(argv, ctypes.c_void_p))


if __name__ == "__main__":
    unittest.main()
