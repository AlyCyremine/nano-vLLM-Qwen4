"""Q6 delivery checks and resident memory regressions."""
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import hashlib
import inspect
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.memory_plan import MIB, MemoryPlan
from nanovllm.weights.manifest import WeightStore
from nanovllm.weights.q6_bridge import Q6Resident, plan_q6_memory
from scripts import qwen4_cli as cli
import qwen4_q2
import qwen4_q6 as bench


MODEL = os.getenv("Q4_MODEL_DIR")
POLICIES = ("static-b", "static-gpu-layers", "dynamic-cache")
FLOORS = dict(host=6144*MIB, commit=5120*MIB)
HASHES = {
    "q3_bridge.dll": "9e9e7183b370afdc1592932212a5cd074c40c6322d19b788a3960772a852ca68",
    "q5_bridge.dll": "6736f12fa6b66d730bb40043b54ecb24e65f338ba6b972a32dad2de891f3768d",
    "q6_bridge.dll": "a0658526df8ba58716fba60fd5196e60b2b47db4df07cb89e406b9be5c168b21",
}


class DeliveryTests(unittest.TestCase):
    def test_missing(self):
        with TemporaryDirectory() as tmp:
            for allow in (False, True):
                with self.subTest(allow=allow):
                    with self.assertRaises(ValueError) as exc:
                        cli.verify_bridge_binary(tmp, "q6_bridge.dll", allow_unverified=allow)
                    self.assertIn(str(Path(tmp).resolve() / "q6_bridge.dll"), str(exc.exception))

    def test_digest_and_override(self):
        self.assertEqual(cli.BRIDGE_SHA256, HASHES)
        self.assertEqual(bench.DLL_HASHES, HASHES)
        parser = cli.build_parser()
        self.assertFalse(parser.parse_args([]).allow_unverified_binary)
        args = parser.parse_args(["--allow-unverified-binary"])
        self.assertTrue(args.allow_unverified_binary)
        data = b"invalid test fixture"
        digest = hashlib.sha256(data).hexdigest()
        with TemporaryDirectory() as tmp:
            for name, expected in HASHES.items():
                path = Path(tmp).resolve() / name.upper()
                path.write_bytes(data)
                with self.assertRaises(ValueError) as exc:
                    cli.verify_bridge_binary(tmp, path.name)
                for item in (str(path), digest, expected):
                    self.assertIn(item, str(exc.exception))
                self.assertEqual(cli.verify_bridge_binary(
                    tmp, path.name, allow_unverified=args.allow_unverified_binary), (path, digest))
            path = Path(tmp).resolve() / "local.dll"
            path.write_bytes(data)
            self.assertEqual(cli.verify_bridge_binary(tmp, path.name), (path, digest))
            for bad in ("../local.dll", str(path), "", " local.dll"):
                with self.assertRaises(ValueError):
                    cli.verify_bridge_binary(tmp, bad, allow_unverified=True)

    def test_no_git(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, PATH=tmp):
            for mode, flags in (("q5", []), ("q6", ["--no-fast-qsa"])):
                args = cli.build_parser().parse_args(["--engine-mode", mode, *flags])
                self.assertEqual(cli.runtime_metadata(args), dict(
                    engine_mode=mode, binary=mode+"_bridge.dll", dll_sha256=None, dll_path=None,
                    expert_policy="static-b", cache_mib=0, threads=8, prefill_chunk=128,
                    git_commit=None, git_dirty=None, fast_qsa=False))


class BudgetTests(unittest.TestCase):
    store = SimpleNamespace(tensors={
        name: SimpleNamespace(name=name, size=65537)
        for name in ("blk.3.attn_k.weight", "token_embd.weight", "blk.40.skip")})

    def test_limits(self):
        self.assertIs(bench.plan_q6_memory, plan_q6_memory)
        for policy in POLICIES:
            for cache in ((0,) if policy == "static-b" else (1, 2048)):
                for length in (1, 256, 257, 1024):
                    options = dict(length=length, expert_policy=policy, cache_mib=cache)
                    plan = MemoryPlan(131072, length)
                    scratch = 16*MIB if cache else 0
                    need = sum(plan.items().values()) + cache*MIB + scratch
                    mem = dict(free=need, **FLOORS)
                    with self.subTest(**options):
                        for extra in (0, 1):
                            result = plan_q6_memory(self.store, None, dict(mem, free=need+extra),
                                                    **options)
                            self.assertEqual(result, dict(plan=plan, expert_budget=cache*MIB,
                                expert_scratch=scratch, total_vram_need=need, remaining=extra))
                        for key, reason in zip(mem, ("CUDA", "RAM", "commit")):
                            with self.assertRaisesRegex(MemoryError, reason):
                                plan_q6_memory(self.store, None, {**mem, key: mem[key]-1}, **options)

    def test_invalid(self):
        for policy in (*POLICIES, "unknown"):
            invalid = (1, -1, False, 0.0) if policy == "static-b" else (0, -1, 2049, True, 1.0)
            for cache in invalid:
                with self.subTest(policy=policy, cache=cache), self.assertRaises(ValueError):
                    plan_q6_memory(self.store, None, {}, expert_policy=policy, cache_mib=cache)
        for length in (0, 1025, True):
            with self.assertRaises(ValueError):
                plan_q6_memory(self.store, None, {}, length=length)


@unittest.skipUnless(MODEL and os.name == "nt" and torch.cuda.is_available(),
                     "Requires Q4_MODEL_DIR and Windows CUDA")
class NativeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.path = Path(MODEL).resolve()
        self.root = self.path.parents[2]
        self.dll = self.root / "runtime/b13735/win"
        self.spec, self.tokenizer = cli.load_metadata(self.path.parent / "hf-metadata")
        self.options = ["--engine-mode", "q6", "--model", str(self.path),
                        "--dll-dir", str(self.dll)]

    def test_entry_limits(self):
        for name, expected in HASHES.items():
            self.assertEqual(cli.verify_bridge_binary(self.dll, name), (self.dll/name, expected))
        with WeightStore(self.path, rehash=False) as store:
            harness = object.__new__(bench.Benchmark)
            harness.store, harness.spec = store, self.spec
            harness.args = SimpleNamespace(dll_dir=self.dll)
            harness.report, harness.events, harness.stats = {"stages": {}}, {}, []
            for policy in POLICIES:
                cache = 0 if policy == "static-b" else 2048
                settings = bench.config(policy, cache)
                args = SimpleNamespace(**settings, dll_dir=self.dll)
                need = sum(MemoryPlan.for_store(store).items().values())
                mem = dict(free=need + (cache+16 if cache else 0)*MIB, **FLOORS)
                for key, reason in zip(mem, ("CUDA", "RAM", "commit")):
                    low = {**mem, key: mem[key]-1}
                    with self.subTest(policy=policy, key=key), ExitStack() as stack:
                        stack.enter_context(redirect_stdout(StringIO()))
                        telemetry = stack.enter_context(patch.object(qwen4_q2, "memory", return_value=low))
                        with self.assertRaisesRegex(MemoryError, reason) as direct:
                            cli.load_model(stack, store, self.spec, args)
                        telemetry.assert_called_once_with()
                        telemetry.reset_mock()
                        stack.enter_context(patch.object(bench.q5, "memory", return_value=dict(
                            low, torch_live=torch.cuda.memory_allocated())))
                        with self.assertRaisesRegex(MemoryError, reason) as via_bench:
                            with harness.session("profile", settings):
                                self.fail("underfunded session admitted")
                        telemetry.assert_not_called()
                        self.assertEqual(str(direct.exception), str(via_bench.exception))
                        self.assertEqual(store.leases, 0)
                # At equality, exercise both entry checks and the real padded backend.
                cache = 0 if policy == "static-b" else 512
                boundary = dict(free=need + (cache+16 if cache else 0)*MIB, **FLOORS)
                actual = qwen4_q2.memory

                def samples():
                    yield dict(boundary, torch_live=torch.cuda.memory_allocated())
                    while True:
                        yield actual()

                with self.subTest(policy=policy), ExitStack() as stack:
                    stack.enter_context(redirect_stdout(StringIO()))
                    stack.enter_context(patch.object(bench.q5, "memory", side_effect=samples()))
                    telemetry = stack.enter_context(patch.object(
                        qwen4_q2, "memory", side_effect=samples()))
                    with harness.session("profile", bench.config(policy, cache)) as group:
                        self.assertEqual(store.leases, 40)
                        self.assertEqual(telemetry.call_count, 2)
                    self.assertEqual(group["status"], "PASS")
                    self.assertEqual(store.leases, 0)
                    self.assertEqual(torch.cuda.memory_allocated(), 0)

    def check_shared(self, model, resident):
        cached = resident.dense.cached
        self.assertEqual(set(cached), set(resident.dense.tensors)-set(resident.bank.idx))
        self.assertTrue(all(t.dtype == torch.float32 and t.is_cuda for t in cached.values()))

        def shared(key, tensor):
            source = cached[key+".weight"]
            self.assertEqual(source.data_ptr(), tensor.data_ptr())
            self.assertEqual(source.untyped_storage().data_ptr(), tensor.untyped_storage().data_ptr())
            self.assertEqual(tensor.dtype, torch.float32)

        self.assertEqual(set(model.qsa), set(range(3, 40, 4)))
        for i, layer in model.qsa.items():
            for attr, name in (("proj_k", "attn_k"), ("proj_v", "attn_v"),
                               ("proj_index_q", "indexer.q_proj"), ("proj_index_k", "indexer.k_proj")):
                shared(f"blk.{i}.{name}", getattr(layer, attr).keywords["weight"])
            for attr in ("attn_q_norm", "attn_k_norm", "index_q_norm", "index_k_norm"):
                shared(f"blk.{i}."+attr.replace("index_", "indexer."), getattr(layer, attr))
        for name in ("key", "value"):
            fn = getattr(model.ple, "proj_"+name)
            shared("blk.1.ple_"+name, inspect.getclosurevars(fn).nonlocals[name])
        for name in ("norm_key", "norm_query", "norm_conv", "conv_weight"):
            shared("blk.1.ple_"+name.replace("conv_weight", "conv1d"), getattr(model.ple, name))

    def test_resident(self):
        args = cli.build_parser().parse_args(self.options)
        with WeightStore(self.path, rehash=False) as store:
            with ExitStack() as stack:
                model, cpu, gpu = cli.load_model(stack, store, self.spec, args)
                resident, = (x for x in gpu.children if isinstance(x, Q6Resident))
                self.assertEqual(resident.pools, {})
                self.assertEqual(resident.pool_budgets, resident.plan.pools())
                self.assertEqual(store.leases, 40)
                self.check_shared(model, resident)
                state = model.new_state()
                torch.cuda.synchronize()
                live = torch.cuda.memory_allocated()
                print("Q6 model + state bytes", live, flush=True)
                # Measured with a6ea392 q6_bridge on the same 40-layer fixture, length 1024.
                pools = sum(resident.pool_budgets.values())
                bf16 = sum(
                    store.tensors[k].size for k in resident.dense.cached if store.tensors[k].type == 30)
                self.assertEqual(pools, 92*MIB + 96*1024)
                # 10 QSA layers (K, V and two index projections), PLE key/value and conv.
                self.assertEqual(bf16, 10*(6*MIB + MIB//2) + 40*MIB + 65536)
                self.assertLessEqual(live, 523963392 - pools - bf16)
                del state
            self.assertEqual(store.leases, 0)
            self.assertFalse(cpu.children or gpu.children or resident.dense.cached)
            self.assertEqual(torch.cuda.memory_allocated(), 0)

    def test_cli(self):
        cases, refs = bench.q5.frozen_cases(self.root/"runs", self.tokenizer)
        out, err = StringIO(), StringIO()
        with TemporaryDirectory() as tmp:
            log = Path(tmp)/"diag.json"
            argv = self.options + ["--diag-log", str(log), "--threads", "6", "--prefill-chunk", "64"]
            for case in ("math", "block"):
                argv.extend(["--ids", ",".join(map(str, cases[case]))])
            with redirect_stderr(err), redirect_stdout(out):
                cli.main(argv)
            self.assertEqual(torch.cuda.memory_allocated(), 0)
            report = json.loads(log.read_text(encoding="utf-8"))
        self.assertEqual(out.getvalue().splitlines(), ["323", "LUNA-27"])
        rows = [json.loads(line) for line in err.getvalue().splitlines() if line.startswith("{")]
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(report["requests"]), 2)
        commit = dirty = None
        if shutil.which("git") and (cli.REPO/".git").exists():
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cli.REPO).decode().strip()
            dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=cli.REPO))
        expected = dict(engine_mode="q6", binary="q6_bridge.dll", dll_path=str(self.dll/"q6_bridge.dll"),
                        dll_sha256=HASHES["q6_bridge.dll"], expert_policy="static-b", cache_mib=0,
                        threads=6, prefill_chunk=64, git_commit=commit, git_dirty=dirty, fast_qsa=True)
        self.assertEqual(report["runtime"], expected)
        for case, row, logged in zip(("math", "block"), rows, report["requests"]):
            self.assertEqual(row, dict(logged, runtime=expected, load_s=report["load_s"]))
            self.assertEqual(row["tokens"], refs[case]["tokens"])
            self.assertEqual(row["stop_reason"], "eos")
