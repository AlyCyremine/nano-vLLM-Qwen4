"""Q7 budget, native lifecycle and standalone reference contracts."""
import gc
import hashlib
import inspect
import json
import math
import os
import subprocess
import unittest
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from nanovllm.engine.memory_plan import MemoryPlan
from nanovllm.weights.manifest import WeightStore
from nanovllm.weights.q6_bridge import Q6Backend, Q6Resident, plan_q6_memory

M = 1 << 20
MEM = dict(host=6144*M, commit=5120*M, free=8192*M)
MODEL = os.getenv("Q4_MODEL_DIR")
WIN = Path(MODEL).resolve().parents[2] / "runtime/b13735/win" if MODEL else None
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class BudgetTests(unittest.TestCase):
    # Fused BF16, padded Q8_0, separate BF16 and F32, and excluded placements.
    store = SimpleNamespace(tensors={
        name: SimpleNamespace(name=name, type=kind, size=size, dims=dims)
        for name, kind, size, dims in (
            ("output_hc_norm.weight", 30, 512, (256,)),
            ("blk.3.attn_k.weight", 8, 544, (256, 2)),
            ("blk.3.attn_k_norm.weight", 30, 128, (64,)),
            ("blk.3.attn_q_norm.weight", 0, 256, (64,)),
            ("blk.40.skip", 0, 128, (32,)),
            ("token_embd.weight", 8, 272, (256, 1)),
            ("blk.1.ffn_gate_exps.weight", 8, 272, (256, 1)))})

    def test_defaults(self):
        params = inspect.signature(MemoryPlan.for_store).parameters
        self.assertEqual(params["max_length"].default, 1024)
        self.assertEqual(params["max_length"].kind, inspect.Parameter.KEYWORD_ONLY)
        plan = MemoryPlan.for_store(self.store)
        self.assertEqual(plan, MemoryPlan(4*65536, 1024))
        self.assertEqual(plan_q6_memory(self.store, None, MEM)["total_vram_need"],
                         sum(plan.items().values()))
        with self.assertRaises(ValueError):
            MemoryPlan.for_store(self.store, 1025)
        self.assertEqual(MemoryPlan.for_store(self.store, 4096, max_length=4096).blocks, 16)

    def test_reject_before_budget(self):
        cases = dict(length=[True, 0, -1, 1.0, 1025], max_length=[True, 0, -1, 1024.0],
                     prefill_chunk=[True, 0, -1, 257, 128.0], compact_state=[0, 1, None],
                     expert_policy=["", "static", None], cache_mib=[False, 0.0, -1, 1])
        invalid = [{key: v} for key, values in cases.items() for v in values]
        invalid.append(dict(length=8193, max_length=8192))
        for policy in ("dynamic-cache", "static-gpu-layers"):
            invalid.extend(dict(expert_policy=policy, cache_mib=v)
                           for v in (True, 1.0, 0, -1, 2049))
        for options in invalid:
            with self.subTest(**options), self.assertRaises(ValueError):
                plan_q6_memory(self.store, None, {}, **options)

    def test_exact_bytes(self):
        for length, chunk, compact, policy, cache in (
                (1, 1, True, "static-b", 0), (4099, 128, True, "static-b", 0),
                (8192, 256, False, "dynamic-cache", 1),
                (32768, 128, True, "static-gpu-layers", 2048)):
            opts = dict(length=length, max_length=32768, prefill_chunk=chunk,
                        compact_state=compact, expert_policy=policy, cache_mib=cache,
                        chunked_attn=False)
            copies = 1 if compact else 2
            expected = dict(bank_weights=1024+896, dense_weights=512,
                            gdn=120*M, gdn_conv=5898240, ple_conv=589824,
                            kv=copies*20480*length, pooled_index=copies*5120*(length//4),
                            raw_index=15360 if compact else 10240*length,
                            rope=(256 if compact else 2560)*length,
                            workspace=max(192*M, (4096+128*chunk)*length),
                            backend_allowance=640*M, reserve=1280*M,
                            expert_budget=cache*M, expert_scratch=16*M if cache else 0)
            need = sum(expected.values())
            exact = dict(MEM, free=need)
            with self.subTest(**opts):
                result = plan_q6_memory(self.store, None, exact, **opts)
                self.assertEqual(result["breakdown"], expected)
                self.assertEqual(result["plan"], MemoryPlan(2432, length))
                self.assertEqual(result["total_vram_need"], need)
                self.assertEqual(result["remaining"], 0)
                for key, reason, deficit in (("host", "RAM", 1), ("commit", "commit", 1),
                                             ("free", "CUDA", 1), ("free", "CUDA", 5120),
                                             ("free", "CUDA", expected["workspace"])):
                    low = {**exact, key: exact[key]-deficit}
                    with self.assertRaisesRegex(MemoryError,
                            f"^{reason}: need {exact[key]}, available {low[key]}$"):
                        plan_q6_memory(self.store, None, low, **opts)


@unittest.skipUnless(MODEL and os.name == "nt", "Requires Windows Q4_MODEL_DIR")
class NativeTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_q6_live_budget_covers_state_and_work_copy(self):
        from unittest.mock import patch
        from scripts import qwen4_cli as cli
        from nanovllm.weights import q6_bridge

        args = cli.build_parser().parse_args(
            ["--engine-mode", "q6", "--model", MODEL, "--dll-dir", str(WIN)])
        spec, _ = cli.load_metadata(Path(MODEL).parent/"hf-metadata")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        reports = []

        # Observe the actual CLI options and result. Always execute the real planner.
        def record(store, gpu, mem, **kwargs):
            report = plan_q6_memory(store, gpu, mem, **kwargs)
            if gpu is not None:
                self.assertIs(kwargs["compact_state"], True)
                reports.append(report["breakdown"])
            return report

        def storage_bytes(tensors):
            unique = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                      for t in tensors}
            return sum(unique.values())

        with WeightStore(MODEL, rehash=False) as store, ExitStack() as stack:
            with patch.object(q6_bridge, "plan_q6_memory", new=record):
                model, _, _ = cli.load_model(stack, store, spec, args)
            budget, = reports
            state = model.new_state()
            with model._transaction(state) as work:
                self.assertIs(work.qsa, state.qsa)
                layers = [layer for s in (state, work) for layer in s.qsa.values()]
                self.assertTrue(all(layer.cfg.compact_index_raw for layer in layers))
            actual = dict(
                kv=storage_bytes(t for x in layers for t in (x.k_cache, x.v_cache)),
                pooled_index=storage_bytes(x.indexer_k_pooled for x in layers),
                raw_index=storage_bytes(x.indexer_k_raw for x in layers),
                rope=storage_bytes(t for x in model.qsa.values()
                                   for t in (x._cos_cache, x._sin_cache)))
            planned = {key: budget[key] for key in actual}
            self.assertEqual(planned, actual)

    def test_hashes(self):
        # Q3 executables pinned at review start. DLLs from Q6 delivery.
        expected = {
            "q3_bridge.dll": "9e9e7183b370afdc1592932212a5cd074c40c6322d19b788a3960772a852ca68",
            "q5_bridge.dll": "6736f12fa6b66d730bb40043b54ecb24e65f338ba6b972a32dad2de891f3768d",
            "q6_bridge.dll": "a0658526df8ba58716fba60fd5196e60b2b47db4df07cb89e406b9be5c168b21",
            "q3_trace.exe": "ee8702331a82a087cf46c6df97ffe579f2ce62dcea4b43244995d5add1679d4c",
            "q3_decode.exe": "11d83013064b514aa8668752717ef529d8da4fc2cac239c792de48121011a7ac"}
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((WIN/name).read_bytes()).hexdigest(), digest, name)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_resident(self):
        opts = dict(length=4096, max_length=4096)
        with WeightStore(MODEL, rehash=False) as store, Q6Backend(WIN, "cuda:0") as gpu:
            with self.assertRaises(ValueError):
                Q6Resident(store, gpu, {}, length=4096, check_memory=False)
            with self.assertRaises(ValueError):
                Q6Resident(store, gpu, {}, check_memory=0)
            with self.assertRaises(MemoryError):
                Q6Resident(store, gpu, dict(MEM, free=0), **opts)
            bad = copy(store)
            bad.tensors = store.tensors.copy()
            name = "blk.3.attn_k.weight"
            t = bad.tensors[name]
            bad.tensors[name] = replace(t, offset=len(store.maps[t.part]))
            with self.assertRaises(ValueError):
                Q6Resident(bad, gpu, {}, check_memory=False, **opts)
            self.assertFalse(gpu.children)
            self.assertEqual(store.leases, 0)
            self.assertEqual(torch.cuda.memory_allocated(), 0)
            live = plan_q6_memory(store, gpu, MEM, **opts)["breakdown"]
            offline = plan_q6_memory(store, None, MEM, **opts)["breakdown"]
            with Q6Resident(store, gpu, {}, check_memory=False, **opts) as resident:
                self.assertIsNone(resident.rope)
                self.assertEqual(resident.pool_budgets, MemoryPlan(0, 4096).pools())
                self.assertEqual(resident.pools, {})
                self.assertTrue(resident.bank.idx.keys().isdisjoint(resident.dense.cached))
                self.assertEqual(live["dense_weights"], sum(
                    x.nbytes for x in resident.dense.cached.values()))
                self.assertEqual(live["bank_weights"], resident.bank.allocated.value)
                self.assertEqual(offline, live)
            resident.close()
            self.assertIsNone(resident.ptr)
            self.assertIsNone(resident.bank.ptr)
            self.assertFalse(resident.dense.cached)
            self.assertFalse(gpu.children)
            self.assertEqual(store.leases, 0)
        gc.collect()
        torch.cuda.synchronize()
        self.assertEqual(torch.cuda.memory_allocated(), 0)


@unittest.skipUnless(os.name == "nt", "Windows PowerShell")
class BuildTests(unittest.TestCase):
    def test_cpu_expert_overrides(self):
        # Metadata alone cannot distinguish a missing override from static B.
        source = (SCRIPTS/"qwen4_reference.cpp").read_text(encoding="utf-8")
        self.assertIn(r'"blk\\." + to_string(i) + "\\.ffn_(gate|up|down)_exps\\.weight"', source)
        self.assertIn("overrides.push_back({pattern.c_str(), ggml_backend_dev_buffer_type(cpu)})",
                      source)
        self.assertIn("mp.tensor_buft_overrides = overrides.data()", source)

    def test_parse_and_conflicts(self):
        # Parse the full script, execute its parameter and guard statements only.
        # A missing guard must never trigger an actual rebuild.
        code = """
        $ErrorActionPreference = 'Stop'
        $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile(
            (Resolve-Path './qwen4_build_q3.ps1').Path, [ref]$null, [ref]$errors)
        if ($errors.Count) { throw $errors[0] }
        $end = $ast.EndBlock.Statements | Where-Object {
            $_.Extent.Text.StartsWith('$repo =') } | Select-Object -First 1
        if (!$end) { throw 'Missing build setup' }
        $guard = [scriptblock]::Create($ast.Extent.Text.Substring(0, $end.Extent.StartOffset))
        & $guard -Q7Ref
        foreach ($flag in 'Trace','Decode','Q5','Q6') {
            $params = @{$flag=$true}
            & $guard @params
            try { & $guard -Q7Ref @params; throw "Accepted $flag" }
            catch { if ($_.Exception.Message -ne 'Select -Q7Ref alone') { throw } }
            Write-Output $flag
        }
        """
        p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", code],
                           cwd=SCRIPTS, capture_output=True, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.split(), [b"Trace", b"Decode", b"Q5", b"Q6"])
        script = (SCRIPTS/"qwen4_build_q3.ps1").read_text(encoding="utf-8")
        self.assertRegex(script, r"if \(\$Q7Ref\) \{\s+@[^\n]+/DQ7_REF[^\n]+"
                                 r"qwen4_reference\.cpp[^\n]+/Fe:q7_ref\.exe")


@unittest.skipUnless(MODEL and os.name == "nt", "Requires Windows Q4_MODEL_DIR")
class ReferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ids = Path(tmp.name)/"ids.txt"
        self.out = Path(tmp.name)/"out"
        self.model, = Path(MODEL).glob("*-00001-of-*.gguf")

    def invoke(self, prompt, ctx=4096, limit=2, threads=8, eos=248046):
        self.ids.write_bytes(prompt.encode("ascii"))
        return subprocess.run([WIN/"q7_ref.exe", self.model, self.ids, self.out,
                               *map(str, (ctx, limit, threads, eos))],
                              cwd=WIN, capture_output=True, timeout=300)

    def test_rejections(self):
        for args, reason in (
                *((("1", ctx), "invalid integer") for ctx in (0, 1, -1, "4K", 2147483648)),
                (("1", 128, 0), "invalid integer"), (("1", 128, 128), "MAX_NEW must"),
                (("1", 128, 1, 0), "invalid integer"),
                (("",), "invalid or empty IDS_FILE"), (("  ",), "empty ID field"),
                (("1,,2",), "empty ID field"), (("1,",), "trailing comma"),
                (("-1",), "invalid integer"), (("2x",), "invalid integer"),
                (("1 " * 4097,), "prompt + MAX_NEW exceeds N_CTX"),
                (("1 " * 4095,), "prompt + MAX_NEW exceeds N_CTX")):
            with self.subTest(reason=reason, prefix=args[0][:8], params=args[1:]):
                p = self.invoke(*args)
                self.assertEqual(p.returncode, 1, p.stderr[-500:])
                self.assertIn(b"ERROR: " + reason.encode(), p.stderr)
                self.assertFalse(self.out.exists())
        self.out.mkdir()
        p = self.invoke("1")
        self.assertEqual(p.returncode, 1)
        self.assertIn(b"ERROR: existing output", p.stderr)
        self.assertEqual(list(self.out.iterdir()), [])

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_vocabulary_bounds(self):
        for prompt, eos, reason in (("2147483647", 248046, b"ID outside vocabulary"),
                                    ("1", 42, b"stop ID absent from GGUF EOG")):
            with self.subTest(prompt=prompt, eos=eos):
                p = self.invoke(prompt, eos=eos)
                self.assertEqual(p.returncode, 1, p.stderr[-500:])
                self.assertIn(b"ERROR: " + reason, p.stderr)
                self.assertFalse(self.out.exists())

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_full_context(self):
        p = self.invoke("248045,\n" + "42 " * 4093)
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        meta = json.loads((self.out/"meta.json").read_bytes())
        for key, value in dict(mode="B", layers_cpu=40, n_gpu_layers=99, moe_cache_bytes=0,
                               share=0, n_ctx=4096, n_batch=128, n_ubatch=128, max_new=2,
                               threads=8, prompt_len=4094).items():
            self.assertEqual(meta[key], value, key)
        self.assertIn(248046, meta["eog"])
        row = json.loads((self.out/"results.jsonl").read_bytes())
        self.assertEqual(row["prompt_len"], 4094)
        self.assertEqual(row["stop"], "length")
        self.assertEqual([s["position"] for s in row["steps"]], [4093, 4094])
        self.assertEqual(row["tokens"], [s["top10"][0][0] for s in row["steps"]])
        for step in row["steps"]:
            top = step["top10"]
            self.assertEqual(len(top), 10)
            self.assertEqual(len({i for i, _ in top}), 10)
            self.assertTrue(all(0 <= i < meta["vocab"] and math.isfinite(v) for i, v in top))
            self.assertEqual(top, sorted(top, key=lambda pair: (-pair[1], pair[0])))
