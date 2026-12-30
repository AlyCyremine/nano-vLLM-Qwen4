"""S0.1 contracts. No benchmark workers, builds or full-model inference."""
import ctypes as C
from contextlib import ExitStack
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qwen4_perf_s0 as perf
import qwen4_q6 as q6
from nanovllm.layers.qsa import _packed_linear
from nanovllm.weights import q6_bridge as bridge
from nanovllm.weights.manifest import WeightStore

STABLE = "q6_bridge.dll"
PROFILE = "q6_profile_bridge.dll"
SHA = "a0658526df8ba58716fba60fd5196e60b2b47db4df07cb89e406b9be5c168b21"
CALLS = dict(gdn_calls=30, qsa_calls=10, hc_calls=10, linear_calls=20, head_calls=1)
MOE = ("input_handoff", "g1", "d2h", "g2_launch", "route", "cpu_expert",
       "g2_join_wait", "h2d", "g3", "output_enqueue")


class ContractTests(unittest.TestCase):
    def test_build_isolation(self):
        # Inspect the build branches without invoking the compiler, even on a regression.
        script = (ROOT / "scripts/qwen4_build_q3.ps1").read_text(encoding="utf-8-sig")
        self.assertIn("[switch]$Q6Profile", script.splitlines()[0])
        guard = re.search(r'if \(\$Q6Profile -and \(([^)]+)\)\) \{ throw ', script)
        self.assertIsNotNone(guard)
        self.assertCountEqual(guard[1].split(" -or "), ["$Q6", "$Q5", "$Q7Ref", "$Decode", "$Trace"])
        for flag, name in (("Q6Profile", "q6_profile_bridge"), ("Q6", "q6_bridge")):
            branch = re.search(r"elseif \(\$" + flag + r"\) \{([^}]+)\}", script)[1]
            self.assertEqual(re.findall(r"'/F[eo]:([^']+)'", branch), [name + ".obj", name + ".dll"])
            self.assertIn("/csrc/q6_bridge.cpp", branch)
            self.assertEqual("/DQ6_PROFILE_HANDOFF" in branch, flag == "Q6Profile")

    def test_stats_layout(self):
        expected = []
        for group in ("gdn", "qsa", "hc", "linear", "head"):
            phases = MOE if group in ("gdn", "qsa") else ("transfer", "compute", "enqueue")
            expected.extend(("double", f"{group}_{phase}_ms") for phase in phases)
            expected.append(("uint64_t", group + "_calls"))
        src = (ROOT / "csrc/q6_bridge.cpp").read_text(encoding="utf-8")
        body = re.search(r"struct Q6HandoffStats \{([^}]+)\};", src)[1]
        self.assertEqual([tuple(s.split()) for s in body.split(";") if s.strip()], expected)
        stats = bridge.Q6HandoffStats
        types = dict(double=C.c_double, uint64_t=C.c_uint64)
        self.assertEqual(stats._fields_, [(name, types[t]) for t, name in expected])
        self.assertEqual((C.sizeof(stats), C.alignment(stats)), (272, 8))
        for i, (_, name) in enumerate(expected):
            self.assertEqual(getattr(stats, name).offset, i * 8, name)
        self.assertEqual(stats(head_calls=2**63 + 1).as_dict()["head_calls"], 2**63 + 1)

    def test_lock_liveness_and_partial_exports(self):
        lock = Lock()
        calls = []

        def record(name, *args):
            self.assertTrue(lock.locked())
            calls.append(name)
            return 0

        bank = bridge.Q6PackedBank.__new__(bridge.Q6PackedBank)
        api = SimpleNamespace(q6_handoff_enable=partial(record, "enable"),
                              q6_handoff_reset=partial(record, "reset"),
                              q6_handoff_read=partial(record, "read"))
        bank.ptr = bridge.P(1)
        bank.backend = SimpleNamespace(lock=lock, live=partial(record, "live"),
                                       check=partial(record, "check"), lib=api)
        self.assertTrue(bank.has_handoff_profile)
        bank.set_handoff_profile(True)
        bank.reset_handoff_profile()
        bank.read_handoff_profile()
        self.assertEqual(calls, ["live", "live", "enable", "check", "live", "reset", "check",
                                 "live", "read", "check"])
        for export in vars(api):
            with self.subTest(export=export), patch.object(api, export, None):
                self.assertFalse(bank.has_handoff_profile)
                self.assertRaises(NotImplementedError, bank.set_handoff_profile, True)
                self.assertRaises(NotImplementedError, bank.reset_handoff_profile)
                self.assertRaises(NotImplementedError, bank.read_handoff_profile)


def small_bank(gpu, weights, store=None):
    """Build a real Q6Bank from a subset of named (GGML type, dims, raw bytes) entries."""
    bank = bridge.Q6PackedBank.__new__(bridge.Q6PackedBank)
    bank.backend, bank.store, bank.ptr = gpu, store, bridge.P()
    bank.ts = {key: SimpleNamespace(dims=dims) for key, (_, dims, _) in weights.items()}
    bank.idx = {key: i for i, key in enumerate(weights)}
    specs = (bridge.Q6Spec * len(weights))()
    for i, (dtype, dims, raw) in enumerate(weights.values()):
        specs[i] = bridge.Q6Spec(dtype, len(dims), (C.c_int64 * 4)(*dims), raw.nbytes, raw.ctypes.data)
    with bank._construct("q6_bank_free"):
        gpu.check(gpu.lib.q6_bank(gpu.arena, specs, len(weights),
                                  C.byref(bank.ptr), C.byref(bridge.S())))
    return bank


def layer_bank(store, gpu):
    # Read only GDN 0, HC/QSA post 3 and the head. The bank copies these weights.
    weights = {}

    def indices(prefix, fields):
        result = []
        for field in fields:
            name = bridge._name(prefix, field)
            t = store.tensors[name]
            raw = bridge.view(store, t)
            if t.type == 30:
                raw = raw.view(np.uint16).astype(np.uint32) << 16
            result.append(len(weights))
            weights[name] = (0 if t.type == 30 else t.type, t.dims, raw)
        return result

    gdn = indices("blk.0.", bridge._HC + bridge._GDN + bridge._POST)
    hc = indices("blk.3.", bridge._HC)
    post = indices("blk.3.", bridge._POST)
    head = indices("", bridge._HEAD)
    bank = small_bank(gpu, weights, store)
    bank.gdn_ids = {0: bridge.Q6LayerIds(*gdn)}
    bank.qsa_post_ids = {3: bridge.Q6QsaPostIds(*post)}
    bank.hc_ids = {(3, "attn"): hc}
    bank.head_ids = head
    return bank


class ScopedTestCase(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.enter = stack.enter_context


@unittest.skipUnless(os.name == "nt" and torch.cuda.is_available(), "Requires Windows CUDA")
class NativeTests(ScopedTestCase):
    @classmethod
    def setUpClass(cls):
        root = q6.q5.deployment()
        cls.dll = root / "runtime/b13735/win"
        if not cls.dll.is_dir():
            raise unittest.SkipTest("Requires the b13735 runtime")
        perf.cli.verify_bridge_binary(cls.dll, STABLE)
        cls.weight = np.array([[2, -1, 4], [0, 3, 1]], dtype=np.float32)

    def linear_bank(self, binary):
        gpu = self.enter(bridge.Q6Backend(self.dll, "cuda:0", binary=binary, scratch_bytes=1024**2))
        self.assertEqual(Path(gpu.lib._name).resolve(), self.dll / binary)
        return self.enter(small_bank(gpu, {"w": (0, (3, 2), self.weight)}))

    def linear(self, bank):
        x = torch.tensor([[1., 2., 3.], [-2., 1., 0.]], device="cuda:0")
        self.assertTrue(torch.equal(bank.linear("w", x).cpu(), x.cpu() @ torch.from_numpy(self.weight).T))

    def test_stable_compatibility(self):
        bank = self.linear_bank(STABLE)
        self.assertEqual(bridge._handoff_api(bank.backend.lib), (None, None, None))
        self.assertIs(bank.has_handoff_profile, False)
        self.assertRaises(NotImplementedError, bank.set_handoff_profile, True)
        self.assertRaises(NotImplementedError, bank.reset_handoff_profile)
        self.assertRaises(NotImplementedError, bank.read_handoff_profile)
        self.linear(bank)

    def test_profile_native_bounds_and_canaries(self):
        bank = self.linear_bank(PROFILE)
        self.assertIs(bank.has_handoff_profile, True)
        enable, reset, read = bridge._handoff_api(bank.backend.lib)
        sentinel = 0xDEADBEEFCAFEBABE
        words = (C.c_uint64 * 36)(*([sentinel] * 36))
        out = C.cast(C.byref(words, 8), C.POINTER(bridge.Q6HandoffStats))
        for code in (enable(None, 1), enable(bank.ptr, -1), enable(bank.ptr, 2),
                     reset(None), read(None, out), read(bank.ptr, None)):
            self.assertEqual(code, -1)
        self.assertEqual(list(words), [sentinel] * 36)
        self.assertEqual(read(bank.ptr, out), 0)
        self.assertEqual(list(words), [sentinel] + [0] * 34 + [sentinel])

    def test_profile_enable_rejects_lossy_coercion(self):
        bank = self.linear_bank(PROFILE)
        accepted = []
        for bad in (1.5, "1", 2**32 + 1, -1, 2):
            bank.set_handoff_profile(False)
            bank.reset_handoff_profile()
            try:
                bank.set_handoff_profile(bad)
            except (TypeError, ValueError, RuntimeError):
                self.linear(bank)
                self.assertEqual(bank.read_handoff_profile()["linear_calls"], 0, bad)
            else:
                self.linear(bank)
                accepted.append((bad, bank.read_handoff_profile()["linear_calls"]))
        self.assertEqual(accepted, [], "unexpectedly accepted (value, subsequent linear_calls)")

    def test_profile_disabled_enabled_reset_and_close(self):
        bank = self.linear_bank(PROFILE)
        zero = bridge.Q6HandoffStats().as_dict()
        self.linear(bank)
        self.assertEqual(bank.read_handoff_profile(), zero)
        bank.set_handoff_profile(True)
        first = perf_counter_ns()
        self.linear(bank)
        self.linear(bank)
        wall = (perf_counter_ns() - first) / 1e6
        data = bank.read_handoff_profile()
        self.assertEqual(data["linear_calls"], 2)
        for key, value in data.items():
            if key.startswith("linear_"):
                self.assertGreater(value, 0, key)
            else:
                self.assertEqual(value, 0, key)
        self.assertLessEqual(sum(v for k, v in data.items() if k.endswith("_ms")), wall)
        bank.set_handoff_profile(False)
        self.linear(bank)
        self.assertEqual(bank.read_handoff_profile(), data)
        bank.reset_handoff_profile()
        self.assertEqual(bank.read_handoff_profile(), zero)
        bank.close()
        self.assertFalse(bank.backend.children)
        for call in (lambda: bank.has_handoff_profile, partial(bank.set_handoff_profile, False),
                     bank.reset_handoff_profile, bank.read_handoff_profile):
            self.assertRaisesRegex(RuntimeError, "Closed", call)

    @unittest.skipUnless(os.getenv("Q4_MODEL_DIR"), "Set Q4_MODEL_DIR for single-token layer probes")
    def test_one_token_layer_segments_and_recovery(self):
        store = self.enter(WeightStore(os.environ["Q4_MODEL_DIR"], rehash=False))
        gpu = self.enter(bridge.Q6Backend(self.dll, "cuda:0", binary=PROFILE))
        cpu = self.enter(bridge.Q6Backend(self.dll, "cpu", binary=PROFILE))
        other = self.enter(bridge.Q6Backend(self.dll, "cuda:0", binary=PROFILE, scratch_bytes=16 * 1024**2))
        bank = self.enter(layer_bank(store, gpu))
        gdn = self.enter(bridge.Q6ExpertLayer(store, cpu, 0))
        qsa = self.enter(bridge.Q6ExpertLayer(store, other, 3, budget=0))
        hidden = torch.ones((1, 4, 2048), device=gpu.device)
        conv = hidden.new_zeros((8192, 3))
        rec = hidden.new_zeros((32, 128, 128))
        bank.set_handoff_profile(True)
        with self.assertRaisesRegex(RuntimeError, "nonfinite router"):
            bank.gdn_moe_layer(0, gdn, torch.full_like(hidden, math.nan), conv, rec)
        self.assertEqual(bank.read_handoff_profile()["gdn_calls"], 0)
        self.assertFalse(conv.any() or rec.any())
        bank.reset_handoff_profile()
        start = perf_counter_ns()
        x, cpu_stats = bank.gdn_moe_layer(0, gdn, hidden, conv, rec)
        y, inj = bank.hc_mix(3, x)
        z, gpu_stats = bank.qsa_post_moe_layer(3, qsa, x, y, inj)
        logits = bank.head_logits(z)
        wall = (perf_counter_ns() - start) / 1e6
        self.assertTrue(torch.isfinite(logits).all())
        data = bank.read_handoff_profile()
        self.assertEqual({k: data[k] for k in CALLS},
                         dict(gdn_calls=1, qsa_calls=1, hc_calls=1, head_calls=1, linear_calls=0))
        self.assertGreater(gpu_stats["bytes"], 0)
        self.assertGreaterEqual(data["gdn_cpu_expert_ms"], cpu_stats["compute_ms"])
        for k, v in data.items():
            if k.startswith("linear_") or k == "qsa_g2_join_wait_ms":
                self.assertEqual(v, 0, k)
            elif k.endswith("_ms"):
                self.assertGreater(v, 0, k)
        self.assertLessEqual(sum(v for k, v in data.items() if k.endswith("_ms")), wall)
        bank.set_handoff_profile(False)
        x2, _ = bank.gdn_moe_layer(0, gdn, hidden, torch.zeros_like(conv), torch.zeros_like(rec))
        self.assertTrue(torch.equal(x, x2))
        self.assertEqual(bank.read_handoff_profile(), data)


def parse(root, mode="baseline", *options):
    return perf.build_parser().parse_args([
        "--mode", mode, "--out", str(root / "out"), "--dll-dir", str(root),
        "--runs", str(root / "runs"), *options])


class RunnerTests(ScopedTestCase):
    def setUp(self):
        super().setUp()
        self.root = Path(self.enter(TemporaryDirectory()))

    def test_defaults_and_rejected_options(self):
        args = parse(self.root)
        self.assertEqual((args.cases, args.warmup, args.repeats), ("513,zh,code", 2, 5))
        self.assertFalse(args.allow_unverified_binary)
        for flag, value in (("--cases", "513, 513"), ("--cases", "zh,bad"), ("--cases", ""),
                            ("--repeats", "0"), ("--warmup", "-1"), ("--max-len", "576"),
                            ("--threads", "65"), ("--prefill-chunk", "257"), ("--binary", "../x")):
            with self.subTest(flag=flag, value=value), self.assertRaises(ValueError):
                perf.main(parse(self.root, "baseline", flag, value))
        self.assertFalse(args.out.exists())

    def test_no_overwrite(self):
        args = parse(self.root)
        args.out.mkdir()
        report = args.out / "report.json"
        report.write_bytes(b"preserve")
        self.assertRaises(FileExistsError, perf.main, args)
        self.assertEqual(report.read_bytes(), b"preserve")
        self.assertEqual(list(args.out.iterdir()), [report])

    def test_corrupt_binary_fails_before_model_load(self):
        self.assertEqual(perf.cli.BRIDGE_SHA256[STABLE], SHA)
        corrupt = b"truncated fixture"
        (self.root / STABLE).write_bytes(corrupt)
        args = parse(self.root)
        with patch.object(perf, "gpu_info", return_value={}), \
                patch.object(q6, "config", side_effect=AssertionError("passed digest gate")):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                perf.main(args)
            report = json.loads((args.out / "report.json").read_bytes())
            self.assertEqual(report["status"], "FAIL")
            self.assertIn(hashlib.sha256(corrupt).hexdigest(), report["error"])
            self.assertIn(SHA, report["error"])
            (self.root / "other.dll").write_bytes(corrupt)
            with self.assertRaisesRegex(ValueError, "locked Q6"):
                perf.engine(parse(self.root, "baseline", "--binary", "other.dll"), {})
            with self.assertRaisesRegex(ValueError, "separate profiling DLL"):
                perf.engine(parse(self.root, "handoff-profile", "--binary", STABLE,
                                  "--allow-unverified-binary"), {})
            with self.assertRaisesRegex(ValueError, "not found"):
                perf.engine(parse(self.root, "handoff-profile"), {})

    def graph_args(self):
        args = parse(self.root, "graph-ab", "--cases", "zh,513", "--binary", STABLE, "--fixed-all")
        args.out.mkdir()
        args.cases = args.cases.split(",")
        perf.cli.resolve_paths(args, self.root)
        return args

    @staticmethod
    def worker(command, *, env, stderr):
        # Stand in only for the expensive benchmark process. Use the real CLI,
        # controller, file handling and report comparison on both sides.
        args = perf.build_parser().parse_args(command[2:])
        disabled = args.out.name == "disabled"
        step = 52 if disabled else 50
        row = dict(tokens=[1, 2], decode_step_ms=[step], prefill_ms=1, first_token_ms=2,
                   decode_tok_s=1000 / step, total_ms=step + 2, task_pass=True)
        case = dict(summary=perf.summarize([row]), cold=row, warmup=[row] * args.warmup,
                    hot=[row] * args.repeats)
        if disabled:
            case["hot"][-1] = dict(row, tokens=[1, 3])
        payload = dict(dll_path=STABLE, dll_sha256=SHA, quality_pass=True,
                       cases={k: case for k in args.cases.split(",")})
        args.out.mkdir()
        (args.out / "report.json").write_text(json.dumps(payload), encoding="utf-8")
        if env.get(perf.DEBUG):
            stderr.write(b"unrelated\nGraph capture\nGraph capture\nINSTANTIATE\n")
        return subprocess.CompletedProcess(command, 0)

    def test_graph_sequence_env_logs_and_drift(self):
        args = self.graph_args()
        original = {"GGML_CUDA_DISABLE_GRAPHS": "parent", "GGML_CUDA_GRAPH_DEBUG": "parent"}
        observations = []

        def launch(command, *, env, stderr):
            self.assertEqual(command[:2], [sys.executable, str(Path(perf.__file__).resolve())])
            parsed = perf.build_parser().parse_args(command[2:])
            self.assertEqual((parsed.mode, parsed.binary, parsed.fixed_all), ("baseline", STABLE, True))
            self.assertEqual({k: os.getenv(k) for k in original}, original)
            observations.append((parsed.out.name, *(env.get(k) for k in original),
                                 parsed.cases, parsed.repeats, parsed.warmup))
            return self.worker(command, env=env, stderr=stderr)

        report = {}
        workers = SimpleNamespace(run=launch, check_output=lambda *a, **kw: b"")
        with patch.dict(os.environ, original), patch.object(perf, "subprocess", workers), \
                patch.object(torch.cuda, "is_initialized", return_value=False):
            perf.graph_ab(args, report)
            self.assertEqual({k: os.getenv(k) for k in original}, original)
        self.assertEqual(observations, [
            ("default", None, None, "zh,513", 5, 2), ("disabled", "1", None, "zh,513", 5, 2),
            ("debug_probe", None, "1", "513", 1, 0)])
        self.assertEqual(report["graph_debug_matching_lines"], 3)
        self.assertEqual(report["graph_debug_excerpt"], ["Graph capture", "INSTANTIATE"])
        for case in args.cases:
            result = report["comparison"][case]
            self.assertFalse(result["tokens_equal"])
            self.assertEqual(result["hot_tokens_equal"], [True] * 4 + [False])
            for stat in ("median", "mean"):
                self.assertEqual(result[stat], dict(default_ms=50, disabled_ms=52, delta_ms=2, change_pct=4))

    def test_graph_stops_on_busy_controller_or_worker_error(self):
        args = self.graph_args()
        with patch.object(torch.cuda, "is_initialized", return_value=True):
            self.assertRaisesRegex(RuntimeError, "CUDA context", perf.graph_ab, args, {})
        fake = SimpleNamespace(check_output=lambda *a, **kw: b'"python.exe","123","q6_bridge.dll"\r\n',
                               run=lambda *a, **kw: subprocess.CompletedProcess(a, 7))
        with patch.object(torch.cuda, "is_initialized", return_value=False), \
                patch.object(perf, "subprocess", fake):
            if os.name == "nt":
                self.assertRaisesRegex(RuntimeError, "already loaded", perf.graph_ab, args, {})
            self.assertFalse(list(args.out.iterdir()))
            fake.check_output = lambda *a, **kw: b""
            self.assertRaisesRegex(RuntimeError, "default exit=7", perf.graph_ab, args, {})
            self.assertEqual(list(args.out.iterdir()), [args.out / "default_stderr.log"])
            self.assertRaises(FileExistsError, perf.graph_ab, args, {})

    def test_graph_rejects_mixed_binaries(self):
        args = self.graph_args()

        def launch(command, **kw):
            result = self.worker(command, **kw)
            path = args.out / "debug_probe/report.json"
            if path.exists():
                data = json.loads(path.read_bytes())
                path.write_text(json.dumps(dict(data, dll_sha256="0" * 64)), encoding="utf-8")
            return result

        workers = SimpleNamespace(run=launch, check_output=lambda *a, **kw: b"")
        with patch.object(torch.cuda, "is_initialized", return_value=False), \
                patch.object(perf, "subprocess", workers):
            self.assertRaisesRegex(ValueError, "different binaries", perf.graph_ab, args, {})


def native_step():
    data = bridge.Q6HandoffStats().as_dict()
    data.update(CALLS, gdn_input_handoff_ms=1.5, gdn_output_enqueue_ms=.5,
                gdn_g1_ms=12.5, qsa_g1_ms=5., gdn_d2h_ms=1., qsa_d2h_ms=.5,
                gdn_g2_launch_ms=.25, qsa_g2_launch_ms=.25,
                gdn_g2_join_wait_ms=.5, qsa_g2_join_wait_ms=.5,
                gdn_h2d_ms=.5, qsa_h2d_ms=.5, gdn_route_ms=.75, qsa_route_ms=.25,
                gdn_cpu_expert_ms=13., qsa_cpu_expert_ms=5.,
                linear_transfer_ms=.5, linear_compute_ms=2., linear_enqueue_ms=.5)
    return data


PY_STEP = dict(embed_ms=1., ple_ms=1., qsa_wall_ms=7., linear_wall_ms=4., expert_compute_ms=16.)


class LedgerTests(unittest.TestCase):
    def test_additive_intervals_and_signal_definitions(self):
        for wall in (50.5, 52., 58.123456):
            row = perf.ledger_step(1, wall, native_step(), PY_STEP)
            self.assertEqual(row["calls"], CALLS)
            parts = row["parts_ms"]
            expected = {k: v for k, v in native_step().items() if k.endswith("_ms")}
            expected.update(embed_ms=1., ple_ms=1., qsa_torch_ms=3., python_and_other_ms=wall - 50.5)
            self.assertEqual(parts, expected)
            self.assertEqual(sum(parts.values()), row["step_wall_ms"])
            self.assertEqual(sum(row["pct"].values()), 100.)
            for name, value in parts.items():
                self.assertAlmostEqual(row["pct"][name], 100 * value / wall)
            self.assertEqual(row["signals"], dict(
                moe_handoff_exposed_ms=4., gdn_handoff_ms=2., gdn_g1_ms=12.5,
                cpu_expert_total_ms=18., cpu_compute_ms=16., route_ms=1., cpu_sched_prepare_ms=3.,
                g2_join_wait_ms=1., python_and_graph_boundary_ms=wall - 48., step_wall_ms=wall))

    def test_reject_incomplete_overlap_or_invalid_intervals(self):
        data = native_step()
        for key in CALLS:
            with self.subTest(counter=key), self.assertRaisesRegex(ValueError, "Incomplete"):
                perf.ledger_step(1, 52., dict(data, **{key: data[key] - 1}), PY_STEP)
        for wall, native, py in ((50.49, data, PY_STEP), (math.inf, data, PY_STEP),
                                 (52, dict(data, head_compute_ms=-.01), PY_STEP),
                                 (52, data, dict(PY_STEP, ple_ms=math.nan)),
                                 (52, data, dict(PY_STEP, linear_wall_ms=7.01))):
            with self.subTest(wall=wall, native=native, py=py), self.assertRaises(ValueError):
                perf.ledger_step(1, wall, native, py)

    def test_s3_thresholds_and_medians(self):
        base = perf.ledger_step(1, 52., native_step(), PY_STEP)
        at = dict(trigger_S3_1=True, trigger_S3_2=True, trigger_S3_3_cpu_sched=True,
                  trigger_S3_3_4layer_fusion=True, above_52ms_warning=False)
        for key, value, flag in (
                ("moe_handoff_exposed_ms", 3.999, "trigger_S3_1"),
                ("gdn_handoff_ms", 1.999, "trigger_S3_2"),
                ("cpu_expert_total_ms", 17.999, "trigger_S3_3_cpu_sched"),
                ("cpu_sched_prepare_ms", 2.999, "trigger_S3_3_cpu_sched"),
                ("python_and_graph_boundary_ms", 3.999, "trigger_S3_3_4layer_fusion"),
                ("step_wall_ms", 52.001, "above_52ms_warning")):
            changed = dict(base, signals=dict(base["signals"], **{key: value}))
            for steps, expected in (([base, changed, base], at),
                                    ([changed, base, changed], dict(at, **{flag: not at[flag]}))):
                with self.subTest(key=key, expected=expected):
                    summary, advice = perf.ledger_summary(steps)
                    self.assertEqual({k: advice[k] for k in at}, expected)
                    self.assertEqual(len(advice["actions"]), sum(expected.values()))
                    self.assertEqual(sum(summary["normalized_median_pct"].values()), 100.)
                    self.assertEqual(sum(summary["mean_pct"].values()), 100.)


class TimedModel:
    """Only model, bank, tokenizer and clock are synthetic. Use QSA's nested partials."""
    has_handoff_profile = True
    eos_token_ids = (7,)

    def __init__(self, costs, *, fail_at=None, callback_ms=0):
        self.bank = self
        self.ns = self.pending = self.reads = self.requests = 0
        self.enabled = False
        self.switches = []
        self.costs, self.fail_at, self.callback_ms = iter(costs), fail_at, callback_ms
        self.ple = SimpleNamespace(forward=lambda: self.advance(1))
        self.qsa = {3: SimpleNamespace(forward=self.attend, **{
            name: partial(_packed_linear, partial(self.linear, name), max_batch=256)
            for name in ("proj_q", "proj_o")})}

    def advance(self, ms):
        self.ns += round(ms * 1_000_000)

    def set_handoff_profile(self, enabled):
        self.switches.append(enabled)
        self.enabled = enabled

    def reset_handoff_profile(self):
        self.pending = 0

    def read_handoff_profile(self):
        self.reads += 1
        return {k: v * self.pending for k, v in native_step().items()}

    def _embed(self):
        self.advance(1)

    def linear(self, name, x):
        self.advance(2)
        return x

    def attend(self):
        layer = self.qsa[3]
        x = layer.proj_q([1])
        self.advance(3)
        return layer.proj_o(x)

    def gdn_moe_layer(self):
        return None, dict(compute_ms=12.)

    def qsa_post_moe_layer(self):
        return None, dict(compute_ms=4.)

    def _run(self, cost):
        self._embed()
        self.ple.forward()
        self.qsa[3].forward()
        self.gdn_moe_layer()
        self.qsa_post_moe_layer()
        if self.requests == self.fail_at:
            raise RuntimeError("injected forward failure")
        self.advance(cost - 9)
        if self.enabled:
            self.pending += 1

    def new_state(self):
        return SimpleNamespace(reset=lambda: self.advance(1))

    def generate(self, prompt, state, *, max_new_tokens, ignore_eos, on_token, **kwargs):
        self.requests += 1
        cost = next(self.costs)
        tokens = [7] * (max_new_tokens if ignore_eos else 1)
        for token in tokens:
            self._run(cost)
            on_token(token)
        return dict(tokens=tokens, stop_reason="max_new_tokens" if ignore_eos else "eos")

    def decode(self, tokens, *, skip_special_tokens):
        self.advance(self.callback_ms)
        return "中文"

    def bindings(self):
        layer = self.qsa[3]
        return (self._run, self._embed, self.ple.forward, layer.forward, layer.proj_q, layer.proj_o,
                self.gdn_moe_layer, self.qsa_post_moe_layer)


class ExperimentTests(ScopedTestCase):
    def experiment(self, costs, *, warmup=0, **options):
        model = TimedModel(costs, **options)
        self.enter(patch.object(perf, "perf_counter_ns", lambda: model.ns))
        args = parse(ROOT, "handoff-profile", "--warmup", str(warmup), "--repeats", "1")
        return perf.Experiment(args, model, model, {"513": [1] * 513, "zh": [2]},
                               {"zh": dict(tokens=[7], text="中文")})

    def test_abba_hot_only_and_nested_probes(self):
        exp = self.experiment([250, 50, 400, 51, 300, 52, 200, 50, 52], warmup=1)
        original = exp.model.bindings()
        report = {}
        exp.profile(report)
        self.assertEqual([b["enabled"] for b in report["abba"]], [False, True, True, False])
        self.assertEqual(exp.model.switches, [False, True, True, False, True, False])
        self.assertEqual(report["perturbation"], dict(off_median_ms=50., on_median_ms=51.5,
                                                      overhead_pct=3., within_3pct=True))
        self.assertTrue(report["tokens_equal"])
        self.assertEqual(exp.model.bindings(), original)
        self.assertEqual(exp.model.reads, 63)
        row = report["profile"]
        self.assertEqual(row["token_count"], 64)
        self.assertEqual(row["decode_step_ms"], [52.] * 63)
        self.assertEqual(row["decode_tok_s"], 1000 / 52)
        self.assertEqual(len(row["ledger"]), 63)
        for i, entry in enumerate(row["ledger"], 1):
            self.assertEqual(entry["step"], i)
            self.assertEqual(entry["calls"], CALLS)
            self.assertEqual(entry["qsa_forward_wall_ms"], 7.)
            self.assertEqual(entry["linear_wall_ms"], 4.)
            self.assertEqual(entry["parts_ms"]["qsa_torch_ms"], 3.)
            self.assertEqual(entry["parts_ms"]["python_and_other_ms"], 1.5)
            self.assertEqual(entry["signals"]["cpu_compute_ms"], 16.)
            self.assertEqual(sum(entry["parts_ms"].values()), 52.)
            self.assertEqual(sum(entry["pct"].values()), 100.)

    def test_perturbation_threshold_at_nanosecond_precision(self):
        # 51,000,000 -> 52,530,000 ns is exactly +3%. One more ns is above it.
        for on, expected in ((52.529999, True), (52.53, True), (52.530001, False)):
            with self.subTest(on=on):
                report = {}
                self.experiment([51, on, on, 51, 52]).profile(report)
                result = report["perturbation"]
                self.assertAlmostEqual(result["overhead_pct"], (on - 51) * 100 / 51)
                self.assertIs(result["within_3pct"], expected, result)

    def test_restore_after_partial_probe_setup_and_ledger_exception(self):
        for broken_projection in (True, False):
            exp = self.experiment([52] * 5, fail_at=5)
            model = exp.model
            if broken_projection:
                model.qsa[3].proj_o = partial(_packed_linear, partial(len))
            original = model.bindings()
            with self.subTest(broken=broken_projection):
                if broken_projection:
                    self.assertRaisesRegex(ValueError, "projection binding", exp.profile, {})
                else:
                    self.assertRaisesRegex(RuntimeError, "injected forward", exp.profile, {})
                self.assertEqual(model.bindings(), original)
                self.assertFalse(model.enabled)

    def test_restore_on_abba_failure(self):
        exp = self.experiment([52, 52], fail_at=2)
        original = exp.model.bindings()
        self.assertRaisesRegex(RuntimeError, "injected forward", exp.profile, {})
        self.assertEqual(exp.model.bindings(), original)
        self.assertFalse(exp.model.enabled, "B failed with handoff profiling still enabled")

    def test_no_profile_abi(self):
        exp = self.experiment([])
        exp.model.has_handoff_profile = False
        self.assertRaisesRegex(ValueError, "Missing Q6 handoff ABI", exp.profile, {})
        self.assertEqual(exp.model.switches, [])

    def test_eos_has_no_decode_speed(self):
        exp = self.experiment([52])
        row = exp.request("zh", "hot")
        self.assertEqual(row["token_count"], 1)
        self.assertTrue(row["task_pass"])
        self.assertEqual(row["decode_step_ms"], [])
        self.assertIsNone(row["decode_tok_s"])
        self.assertEqual(perf.summarize([row])["decode_tok_s"]["count"], 0)

    def test_model_step_excludes_tokenizer_callback(self):
        exp = self.experiment([52], callback_ms=5)
        row = exp.request("513", "hot")
        self.assertEqual((row["prefill_ms"], row["first_token_ms"]), (52., 52.))
        self.assertEqual(row["total_ms"], 1 + 64 * (52 + 5) + 5)
        self.assertEqual(set(row["decode_step_ms"]), {52.})
        self.assertEqual(row["decode_tok_s"], 1000 / 52)


if __name__ == "__main__":
    unittest.main()
