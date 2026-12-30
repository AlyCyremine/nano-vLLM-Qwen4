"""S2.2 contracts using the installed Q9 DLL, small tensors and the S1.4 model."""
import ctypes as C
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stderr, redirect_stdout
import gc
import hashlib
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.models import qwen4_q6 as engine
from nanovllm.weights import q9_ops as q9
from scripts import qwen4_perf_s22 as perf
from tests import test_perf_s14 as s14
from tests import test_perf_s21 as s21
import qwen4_q6 as q6


CUDA = "cuda:0"
native = unittest.skipUnless(s14.WINDOWS_CUDA, "Requires Windows CUDA and the installed Q9 DLL")
LENGTHS = (1, 2, 3, 4, 5, 255, 256, 257, 1023, 1024, 1025, 248320, 248321,
           255 * 1024, 256 * 1024, 256 * 1024 + 1, 257 * 1024 + 3)
BAD = (math.nan, math.inf, -math.inf)
NON_BOOLS = (0, 1, None, "true")


def layout(n):
    g = min(256, (n + 1023) // 1024)
    return g, sum((g * width + 15) // 16 * 16 for width in (4, 8, 4))


def buffers(n):
    return dict(workspace=torch.empty(layout(n)[1], dtype=torch.uint8, device=CUDA),
                out_dev=torch.empty(2, dtype=torch.int64, device=CUDA),
                out_cpu=torch.empty(2, dtype=torch.int64, pin_memory=True))


def release_cuda():
    gc.collect()
    torch.cuda.synchronize()
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is not None:
        clear()
    torch.cuda.empty_cache()


@native
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ops = q9.load_q9_ops()
        cls.addClassCleanup(cls.ops.close)

    def test_c_abi_signature_version_size_and_bounds(self):
        lib = self.ops._lib
        size, run = lib.q9_finite_argmax_workspace_bytes, lib.q9_finite_argmax_f32
        self.assertEqual(lib.q9_ops_abi_version.argtypes, [])
        self.assertIs(lib.q9_ops_abi_version.restype, C.c_uint32)
        self.assertEqual(lib.q9_ops_abi_version(), 1)
        self.assertEqual(size.argtypes, [C.c_int64, C.POINTER(C.c_int32), C.POINTER(C.c_size_t)])
        self.assertEqual(run.argtypes, [C.c_void_p, C.c_int64, C.c_void_p, C.c_size_t,
                                       C.c_void_p, C.c_void_p])
        self.assertIs(size.restype, C.c_int32)
        self.assertIs(run.restype, C.c_int32)
        g, nb = C.c_int32(-1), C.c_size_t(987)
        for n, blocks, count in ((0, g, nb), (-1, g, nb), (-2**63, g, nb),
                                 (1, None, nb), (1, g, None)):
            self.assertEqual(size(n, blocks, count), -1)
            self.assertEqual((g.value, nb.value), (-1, 987))
        for n in (*LENGTHS, 2**31 + 1, 2**63 - 1):
            with self.subTest(n=n):
                self.assertEqual(size(n, g, nb), 0)
                self.assertEqual((g.value, nb.value), layout(n))
                self.assertEqual(self.ops.workspace_bytes(n), nb.value)
        for n in (None, True, 1., "1", -1, 0, 2**63):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "int64"):
                self.ops.workspace_bytes(n)

    def test_c_abi_rejects_invalid_calls_before_writing(self):
        n = 1025
        x = torch.arange(n + 4, device=CUDA, dtype=torch.float32)
        size = layout(n)[1]
        w = torch.full((size + 16,), 0xA5, dtype=torch.uint8, device=CUDA)
        out = torch.full((4,), -77, dtype=torch.int64, device=CUDA)
        run = self.ops._lib.q9_finite_argmax_f32
        args = [x.data_ptr(), n, w.data_ptr(), size, out.data_ptr(), None]
        for slot, value in ((0, None), (2, None), (4, None), (1, 0), (1, -1), (1, -2**63),
                            (3, 0), (3, size - 1), (0, args[0] + 1), (2, args[2] + 8),
                            (4, args[4] + 4)):
            bad = args.copy()
            bad[slot] = value
            with self.subTest(slot=slot, value=value):
                self.assertEqual(run(*bad), -1)
        torch.cuda.synchronize()
        self.assertEqual(out.tolist(), [-77] * 4)
        self.assertEqual(w.tolist(), [0xA5] * (size + 16))
        self.assertEqual(run(*args), 0)  # Null stream is the default stream.
        torch.cuda.synchronize()
        self.assertEqual(out.tolist(), [n - 1, 1, -77, -77])
        self.assertEqual(w[size:].tolist(), [0xA5] * 16)

    def test_dll_hash_version_failure_and_close(self):
        path = self.ops.dll_path
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(self.ops.sha256, digest)
        with self.assertRaisesRegex(ValueError, "either"):
            q9.load_q9_ops(path.parent, dll_path=path)
        with patch.object(C, "CDLL", side_effect=AssertionError("loaded before hash check")), \
                self.assertRaisesRegex(ValueError, "SHA-256"):
            q9.load_q9_ops(dll_path=path, expected_sha256="0" * 64)
        # Simulate a different version on an independent, real library handle.
        other = C.CDLL(str(path))
        other.q9_ops_abi_version.errcheck = lambda version, fn, args: version + 1
        with patch.object(C, "CDLL", return_value=other), self.assertRaisesRegex(RuntimeError, "ABI"):
            q9.load_q9_ops(path.parent)
        ops = q9.load_q9_ops(dll_path=path, expected_sha256=digest.upper())
        self.addCleanup(ops.close)
        x = torch.arange(8, device=CUDA, dtype=torch.float32)
        self.assertEqual(ops.finite_argmax_f32(x), (7, True))
        ops.close()
        ops.close()
        for fn, arg in ((ops.workspace_bytes, 8), (ops.finite_argmax_f32, x),
                        (ops.finite_argmax_token, x)):
            with self.assertRaisesRegex(RuntimeError, "closed"):
                fn(arg)

    def test_lengths_offsets_tail_and_guards(self):
        rng = torch.Generator(device=CUDA).manual_seed(22)
        for n, offset in product(LENGTHS, range(4)):
            with self.subTest(n=n, offset=offset):
                # Nonfinite sentinels on both sides expose reads into the next float4.
                src = torch.full((n + 12,), math.inf, device=CUDA)
                x = src[4 + offset:4 + offset + n]
                self.assertEqual(x.data_ptr() % 16, 4 * offset)
                x.normal_(generator=rng)
                before = src.clone()
                size = layout(n)[1]
                w = torch.full((size + 32,), 0xFF, device=CUDA, dtype=torch.uint8)
                y = torch.full((4,), -17, device=CUDA, dtype=torch.int64)
                host = torch.full((4,), -23, dtype=torch.int64, pin_memory=True)
                buf = dict(workspace=w[16:-16], out_dev=y[1:3], out_cpu=host[1:3])
                result = self.ops.finite_argmax_f32(x, **buf)
                self.assertIs(type(result[0]), int)
                self.assertIs(result[1], True)
                self.assertEqual(result[0], int(x.argmax()))
                s14.exact(src, before)
                x.fill_(-torch.finfo(torch.float32).max)
                self.assertEqual(self.ops.finite_argmax_f32(x, **buf), (0, True))
                x.fill_(5.)
                self.assertEqual(self.ops.finite_argmax_f32(x, **buf), (0, True))
                x[-1] = 6.
                self.assertEqual(self.ops.finite_argmax_f32(x, **buf), (n - 1, True))
                self.assertEqual(y.tolist(), [-17, n - 1, 1, -17])
                self.assertEqual(host.tolist(), [-23, n - 1, 1, -23])
                self.assertEqual(w[:16].tolist() + w[-16:].tolist(), [0xFF] * 32)

    def test_ties_signed_zero_subnormal_and_last_block(self):
        for offset in range(4):
            x = torch.empty(262149 + offset, device=CUDA)[offset:]
            for left, right in ((3., 3.), (-0., 0.), (0., -0.)):
                with self.subTest(offset=offset, left=left, right=right):
                    x.fill_(-1.)
                    x[1023], x[1024], x[262144], x[-1] = left, right, right, right
                    self.assertEqual(self.ops.finite_argmax_f32(x), (1023, True))
            x.fill_(-1.)
            x[262143] = 7.
            self.assertEqual(self.ops.finite_argmax_f32(x), (262143, True))
            # Construct exact IEEE-754 bit patterns independently of CPU denormal handling.
            for bits, best in (([0, 1, 2, 2], 2), ([-2147483646, -2147483647], 1)):
                x.fill_(-1.)
                x[:len(bits)].view(torch.int32).copy_(torch.tensor(bits, dtype=torch.int32))
                self.assertEqual(self.ops.finite_argmax_f32(x), (best, True))

    def test_bad_values_propagate_from_every_region(self):
        for n, offset in product((1, 5, 1025, 248320, 248321, 262149), range(4)):
            x = torch.empty(n + offset, device=CUDA)[offset:]
            buf = buffers(n)
            for value, pos in product(BAD, sorted({0, n // 2, n - 1, min(1024, n - 1),
                                                   min(262143, n - 1)})):
                with self.subTest(n=n, offset=offset, pos=pos, bad=value):
                    x.fill_(-1.)
                    x[min(1, n - 1)] = 90.
                    x[pos] = value
                    token, finite = self.ops.finite_argmax_f32(x, **buf)
                    self.assertIs(finite, False)
                    self.assertEqual(token, 0)
                    self.assertEqual(buf["out_cpu"].tolist(), [0, 0])
            x.fill_(math.nan)
            with self.assertRaisesRegex(ValueError, "^Non-finite Qwen4 output$"):
                self.ops.finite_argmax_token(x, **buf)
            x.fill_(1.)
            self.assertEqual(self.ops.finite_argmax_f32(x, **buf), (0, True))

    def test_invalid_inputs_and_custom_storage(self):
        run = self.ops.finite_argmax_f32
        x = torch.arange(64, device=CUDA, dtype=torch.float32)
        for bad in (None, [1], x.cpu(), x[:0], x[0], x.view(2, -1), x[::2],
                    x.half(), x.double(), x.int(), x._neg_view()):
            with self.subTest(kind=str(type(bad)), shape=getattr(bad, "shape", None)), \
                    self.assertRaisesRegex(ValueError, "CUDA float32"):
                run(bad)
        buf = buffers(len(x))
        w, y, host = buf.values()
        for name, invalid, message in (
            ("workspace", (0, w[:-1], w.float(), w.cpu(), w.repeat(2)[::2],
                           w.repeat(2)[1:1 + w.numel()]), "workspace"),
            ("out_dev", (0, y[:1], y.int(), y.cpu(), y.repeat(2)[::2], y.view(2, 1),
                         y._neg_view()), "output"),
            ("out_cpu", (0, host[:1], host.float(), y, host.repeat(2)[::2], host.view(1, 2),
                         host._neg_view(), torch.empty_like(host, pin_memory=False)), "output"),
        ):
            for i, bad in enumerate(invalid):
                with self.subTest(name=name, i=i), self.assertRaisesRegex(ValueError, message):
                    run(x, **{**buf, name: bad})
        for overlap in (dict(workspace=x.view(torch.uint8)), dict(out_dev=x.view(torch.int64)[:2]),
                        dict(out_dev=w.view(torch.int64)[-2:])):
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                run(x, **{**buf, **overlap})
        self.assertEqual(run(x, **buf), (63, True))

    def test_nondefault_stream_producer_and_captured_native_launches(self):
        stream = torch.cuda.Stream(device=CUDA)
        self.assertNotEqual(stream.cuda_stream, 0)
        n = 248321
        x = torch.zeros(n, device=CUDA)
        buf = buffers(n)
        self.assertEqual(self.ops.finite_argmax_f32(x, **buf), (0, True))
        lib = self.ops._lib
        run = lib.q9_finite_argmax_f32
        seen = []

        def observe(*args):
            seen.append(args[-1])
            return run(*args)

        with torch.cuda.stream(stream), patch.object(lib, "q9_finite_argmax_f32", observe):
            torch.cuda._sleep(8_000_000)
            x[-1] = 99.
            self.assertEqual(self.ops.finite_argmax_f32(x, **buf), (n - 1, True))
            self.assertEqual(seen, [stream.cuda_stream])
        # Only launches enqueued on the captured stream can update y on replay.
        w, y, _ = buf.values()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            rc = run(x.data_ptr(), n, w.data_ptr(), w.numel(), y.data_ptr(), stream.cuda_stream)
        self.assertEqual(rc, 0)
        with torch.cuda.stream(stream):
            for pos, value, expected in ((17, 4., [17, 1]), (1024, math.nan, [0, 0]),
                                         (n - 2, 9., [n - 2, 1])):
                x.zero_()
                x[pos] = value
                y.fill_(-1)
                graph.replay()
                self.assertEqual(y.tolist(), expected)


@contextmanager
def small_model():
    # Keep real transactions, PLE, QSA, output selection and DLL loading.
    with patch.multiple(engine, _GDN=(0, 1, 2), _QSA=(3, 7)), s14.small_model(CUDA) as model:
        model.bank.backend.lib = SimpleNamespace(_name=str(q9._default_dir() / s14.STABLE))
        yield model


class ModelTests(unittest.TestCase):
    state_equal = s14.StateChecks.state_equal

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_resident_default_opt_in_and_strict_setter(self):
        with s21.ModelTests().resident("cpu") as model:
            self.assertIs(model.fused_finite_argmax, False)
            self.assertIsNone(model._q9_ops)
            for flag, bad in product((False, True), NON_BOOLS):
                with self.subTest(flag=flag, bad=bad):
                    model.fused_finite_argmax = flag
                    with self.assertRaisesRegex(ValueError, "bool.*fused_finite_argmax"):
                        model.fused_finite_argmax = bad
                    self.assertIs(model.fused_finite_argmax, flag)
                    with self.assertRaisesRegex(ValueError, "bool.*fused_finite_argmax"):
                        engine.Qwen4Q6Model.from_resident(None, None, None, None, fused_finite_argmax=bad)
        with s21.ModelTests().resident("cpu", fused_finite_argmax=True) as model:
            self.assertIs(model.fused_finite_argmax, True)
            self.assertIsNone(model._q9_ops)

    @native
    def test_real_selector_matches_every_token_reuses_buffers_and_closes(self):
        def exercise(fast):
            calls = []
            select = q9.Q9Ops.finite_argmax_f32

            def observe(ops, x, **buf):
                result = select(ops, x, **buf)
                calls.append((result, tuple(buf[k].data_ptr() for k in ("workspace", "out_dev", "out_cpu"))))
                return result

            with small_model() as model, patch.object(q9.Q9Ops, "finite_argmax_f32", observe):
                self.assertIs(model.fused_finite_argmax, False)
                model.fast_dispatch = fast
                prompt = [1, 2, 3, 4, 5, 6, 7]
                opts = dict(max_new_tokens=5, prefill_chunk=3, ignore_eos=True)
                baseline, state = model.new_state(), model.new_state()
                expected = model.generate(prompt, baseline, **opts)
                self.assertIsNone(model._q9_ops)
                self.assertFalse(calls)
                model.fused_finite_argmax = True
                emitted = []
                actual = model.generate(prompt, state, on_token=emitted.append, **opts)
                for key in ("tokens", "stop_reason", "early_eos", "forced_trace", "read_bytes"):
                    self.assertEqual(actual[key], expected[key])
                self.assertEqual(emitted, expected["tokens"])
                self.assertEqual(len(emitted), 5)
                self.assertEqual([pair for pair, _ in calls], [(t, True) for t in emitted])
                self.assertEqual(len({ptrs for _, ptrs in calls}), 1)
                self.assertEqual(state.seq_len, 11)
                self.state_equal(state, baseline)
                ops = model._q9_ops
                self.assertIsInstance(ops, q9.Q9Ops)
                model.fused_finite_argmax = False
                state.reset()
                self.assertEqual(model.generate(prompt, state, **opts)["tokens"], emitted)
                self.assertEqual(len(calls), 5)
            self.assertIsNone(model._q9_ops)
            model.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                ops.workspace_bytes(32)

        for fast in (False, True):
            with self.subTest(fast=fast):
                exercise(fast)
                release_cuda()
                self.assertEqual((torch.cuda.memory_allocated(), torch.cuda.memory_reserved()), (0, 0))

    @native
    def test_nonfinite_prefill_and_decode_restore_all_state_and_retry(self):
        head = s14.TensorBank.head_logits
        with small_model() as model:
            state = model.new_state()
            model.prefill([4] * 7, state)
            before, version = state.clone(), state._version
            ref = state.clone()
            expected = model.generate([2, 3], ref, max_new_tokens=3)["tokens"]
            model.fused_finite_argmax = True
            for value, step in product(BAD, (0, 2)):
                emitted = []

                def corrupt(bank, h, *, out=None):
                    logits = head(bank, h, out=out)
                    if len(emitted) == step:
                        logits[0, 7] = value
                    return logits

                with self.subTest(bad=value, step=step):
                    with patch.object(s14.TensorBank, "head_logits", corrupt), \
                            self.assertRaisesRegex(ValueError, "^Non-finite Qwen4 output$"):
                        model.generate([2, 3], state, max_new_tokens=3, on_token=emitted.append)
                    self.assertEqual(emitted, expected[:step])
                    self.assertIsNotNone(model._q9_ops)
                    self.assertEqual(state._version, version)
                    self.state_equal(state, before)
            self.assertEqual(model.generate([2, 3], state, max_new_tokens=3)["tokens"], expected)
            self.assertEqual(state._version, version + 1)
            self.state_equal(state, ref)

    @native
    def test_full_logits_nodes_profile_and_forcing_bypass_selector(self):
        with small_model() as model:
            a, b = model.new_state(), model.new_state()
            for method, options in (("forward_chunk", {}), ("forward_chunk", dict(all_logits=True)),
                                    ("forward_chunk", dict(record_nodes=True, all_logits=True)),
                                    ("prefill", dict(prefill_chunk=2)), ("prefill", dict(record_nodes=True)),
                                    ("forward_chunk", dict(compute_logits=False))):
                with self.subTest(method=method, options=options):
                    invoke = getattr(model, method)
                    model.fused_finite_argmax = False
                    expected = invoke([2, 1, 3], a, **options)
                    model.fused_finite_argmax = True
                    actual = invoke([2, 1, 3], b, **options)
                    if options.get("record_nodes"):
                        (actual, nodes), (expected, ref) = actual, expected
                        self.assertEqual(nodes.keys(), ref.keys())
                        self.assertIn("logits", nodes)
                        for key, tensor in nodes.items():
                            s14.exact(tensor, ref[key])
                    s14.exact(actual, expected)
                    if options.get("compute_logits", True):
                        self.assertEqual(actual.shape, (3 if options.get("all_logits") else 1, 32))
                    self.state_equal(a, b)
            for options in (dict(profile=True), dict(forced_tokens=[8, 6, 4])):
                model.fused_finite_argmax = False
                expected = model.generate([2], a, max_new_tokens=3, **options)
                model.fused_finite_argmax = True
                actual = model.generate([2], b, max_new_tokens=3, **options)
                self.assertEqual(actual["tokens"], expected["tokens"])
                self.assertEqual(actual["forced_trace"], expected["forced_trace"])
                if options.get("profile"):
                    self.assertEqual([len(row["moe_stats"]) for row in actual["profile"]], [5] * 3)
                else:
                    self.assertEqual([row["token"] for row in actual["forced_trace"]], [8, 6, 4])
                    self.assertTrue(all(len(row["top10"]) == 10 for row in actual["forced_trace"]))
                self.state_equal(a, b)
            self.assertIsNone(model._q9_ops)


class ScriptTests(unittest.TestCase):
    def args(self, mode, *opts):
        return perf.build_parser().parse_args(
            ["--mode", mode, "--out", "unused", "--runs", "unused-runs", *opts])

    def test_parser_bounds_and_exclusive_output(self):
        defaults = self.args("microbench")
        self.assertEqual((defaults.iters, defaults.warmup_pairs, defaults.pairs), (3, 1, 3))
        for argv in ([], ["--mode", "microbench"], ["--out", "unused"],
                     ["--mode", "invalid", "--out", "unused"],
                     ["--mode", "ab-short", "--pair", "1", "--out", "unused"],
                     ["--mode", "ncu-target", "--iters", "inf", "--out", "unused"]):
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as e:
                perf.build_parser().parse_args(argv)
            self.assertEqual(e.exception.code, 2)
        for mode, key, value in (("ncu-target", "--iters", "0"), ("ab-short", "--pairs", "0"),
                                 ("ab-short", "--warmup-pairs", "-1")):
            with self.subTest(key=key), patch.object(Path, "mkdir") as mkdir, \
                    self.assertRaisesRegex(ValueError, "positive"):
                perf.main(self.args(mode, key, value))
            mkdir.assert_not_called()
        with patch.object(Path, "mkdir", autospec=True, side_effect=FileExistsError) as mkdir, \
                patch.object(Path, "open") as opened, self.assertRaises(FileExistsError):
            perf.main(defaults)
        mkdir.assert_called_once_with(defaults.out, parents=True, exist_ok=False)
        opened.assert_not_called()

    def test_microbench_clock_must_advance_and_be_finite(self):
        for elapsed in (0, -1, *BAD):
            with self.subTest(elapsed=elapsed), patch.object(perf, "perf_counter_ns", side_effect=[0, elapsed]), \
                    self.assertRaisesRegex(ValueError, "finite positive elapsed_us"):
                perf.benchmark(lambda: None)

    def run_script(self, args, error=None):
        # Only redirect the report. Preserve binary reads and real JSON serialization.
        output, writes = StringIO(), []
        original_open = Path.open

        def open_file(path, mode="r", **kw):
            if mode in ("r", "rb"):
                return original_open(path, mode, **kw)
            writes.append((path, mode, kw))
            return nullcontext(output)

        with redirect_stdout(StringIO()), patch.object(Path, "mkdir", autospec=True) as mkdir, \
                patch.object(Path, "open", open_file), patch.object(json, "dumps", wraps=json.dumps) as dumps, \
                patch("subprocess.Popen", side_effect=AssertionError("unexpected subprocess")) as proc:
            with self.assertRaisesRegex(*error) if error else nullcontext():
                perf.main(args)
            mkdir.assert_called_once_with(args.out, parents=True, exist_ok=False)
            proc.assert_not_called()
            self.assertEqual(writes, [(args.out / "report.json", "x", dict(encoding="utf-8"))])
            self.assertIs(dumps.call_args.kwargs["allow_nan"], False)
        report = json.loads(output.getvalue(), parse_constant=self.fail)
        self.assertEqual((report["mode"], report["clock"]), (args.mode, "perf_counter_ns"))
        self.assertEqual(report["status"], "FAIL" if error else "PASS")
        if error:
            self.assertRegex(report["error"], error[1])
        return report

    @native
    def test_standalone_real_dll_iterations_metrics_and_release(self):
        release_cuda()
        folder = q9._default_dir()
        path = folder / "q9_ops.dll"
        select = q9.Q9Ops.finite_argmax_f32
        calls = []

        def observe(ops, x, **buf):
            calls.append((ops, tuple(t.data_ptr() for t in buf.values())))
            return select(ops, x, **buf)

        for mode in ("ncu-target", "microbench"):
            calls.clear()
            args = self.args(mode, "--dll-dir", str(folder), "--iters", "2")
            with self.subTest(mode=mode), patch.object(q9.Q9Ops, "finite_argmax_f32", observe):
                report = self.run_script(args)
                self.assertEqual(report["released"], dict(torch_live=0, torch_reserved=0))
                self.assertEqual((torch.cuda.memory_allocated(), torch.cuda.memory_reserved()), (0, 0))
                self.assertEqual(report["n"], 248320)
                self.assertEqual(Path(report["q9_path"]), path)
                self.assertEqual(report["q9_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertIsNone(calls[0][0]._lib)
                self.assertEqual(len({ptrs for _, ptrs in calls if ptrs}), 1)
                if mode == "ncu-target":  # Just the workload, never run ncu.
                    self.assertEqual((report["warmup"], report["iterations"], len(calls)), (3, 2, 5))
                    self.assertNotIn("baseline", report)
                    continue
                self.assertEqual((report["warmup"], report["iterations"]), (50, 500))
                self.assertTrue(set(LENGTHS[:13]) <= set(report["boundaries"]["lengths"]))
                self.assertEqual(len(calls), report["boundaries"]["checks"] + 1 + 50 + 500)
                for key in ("baseline", "fused"):
                    row = report[key]
                    for metric in ("median_us", "mean_us", "effective_GB_s"):
                        self.assertTrue(math.isfinite(row[metric]) and row[metric] > 0)
                    self.assertAlmostEqual(row["effective_GB_s"], 248320 * 4 / (1000 * row["median_us"]))
                self.assertAlmostEqual(report["median_speedup"],
                                       report["baseline"]["median_us"] / report["fused"]["median_us"])

    @native
    def test_standalone_failures_write_strict_json_and_release_cuda(self):
        folder = q9._default_dir()
        randn = torch.randn

        def bad_input(*args, **kwargs):
            x = randn(*args, **kwargs)
            x[-1] = math.nan
            return x

        cases = (("microbench", patch.object(perf, "perf_counter_ns", return_value=0),
                  (ValueError, "finite positive elapsed_us")),
                 ("ncu-target", patch.object(torch, "randn", bad_input),
                  (RuntimeError, "Unexpected non-finite input")))
        for mode, fault, error in cases:
            with self.subTest(mode=mode), fault:
                release_cuda()
                try:
                    report = self.run_script(self.args(mode, "--dll-dir", str(folder)), error)
                    observed = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
                    self.assertEqual((observed, report.get("released")),
                                     ((0, 0), dict(torch_live=0, torch_reserved=0)))
                finally:
                    # Isolate subsequent tests even if main failed to release memory.
                    release_cuda()

    def run_ab(self, fault=None, error=None):
        # Feed controlled generation records to the real ab_short, trials, resource
        # checks and report writer. Never construct a 35B model or map its weights.
        args = self.args("ab-short", "--warmup-pairs", "1", "--pairs", "2")
        calls = []
        store = SimpleNamespace(leases=0)
        bridge = Path(s14.STABLE)
        ids = [7] * (512 if fault == "length" else 513)
        state = SimpleNamespace(qsa={i: SimpleNamespace(k_cache=SimpleNamespace(shape=(1024,)))
                                     for i in engine._QSA}, resets=0)
        state.reset = lambda: setattr(state, "resets", state.resets + 1)
        model = SimpleNamespace(qsa={i: SimpleNamespace(cfg=SimpleNamespace(max_seq_len=1024))
                                     for i in state.qsa}, qsa_cuda_graph=fault != "graphs",
                                new_state=lambda: state, _q9_ops=SimpleNamespace(sha256="a" * 64))
        bad_times = {"negative": -1., "zero": 0., "nan": math.nan, "inf": math.inf, "bool": True}

        def generate(prompt, slot, **kw):
            self.assertIs(slot, state)
            self.assertEqual(state.resets, len(calls) + 1)
            self.assertEqual(prompt, ids)
            self.assertEqual(kw, dict(max_new_tokens=64, prefill_chunk=128, ignore_eos=True))
            i = len(calls)
            self.assertIs(type(model.fused_finite_argmax), bool)
            calls.append(model.fused_finite_argmax)
            base = 100 if i < 4 else (10, 8, 7, 9)[i % 4]
            steps = [base + j % 3 for j in range(63)]
            tokens = list(range(64))
            if fault == "token" and i >= 4:
                tokens[-1] += 1
            if fault == "tokens":
                tokens.pop()
            if fault == "steps":
                steps.pop()
            if fault in bad_times:
                steps[-1] = bad_times[fault]
            return dict(tokens=tokens, decode_step_ms=steps)

        model.generate = generate

        def load(stack, weights, spec, opts, *, max_len, threads):
            self.assertIs(weights, store)
            self.assertEqual((opts.binary, opts.expert_policy, max_len, threads, opts.max_new_tokens),
                             (s14.STABLE, "static-b", 1024, 8, 64))
            opts.dll_path, opts.dll_sha256 = bridge, "changed" if fault == "digest" else s14.SHA
            store.leases = 1
            stack.callback(setattr, store, "leases", 0)
            backends = [SimpleNamespace(children={1}, arena=True) for _ in range(2)]
            for backend in backends:
                stack.callback(backend.children.clear)
                stack.callback(setattr, backend, "arena", fault == "arena")
            return model, *backends

        def snapshot():
            return dict(torch_live=0, torch_reserved=int(bool(calls) and fault == "reserved"))

        cuda = SimpleNamespace(set_device=lambda device: self.assertEqual(device, 0),
                               synchronize=lambda: None, empty_cache=lambda: None)
        runtime = SimpleNamespace(cuda=cuda, _C=SimpleNamespace())
        clock = [0, 0] if fault == "clock" else range(0, 10**10, 10**7)
        with ExitStack() as patches:
            enter = patches.enter_context
            enter(patch.multiple(q6, torch=runtime, C=SimpleNamespace(), snapshot=snapshot))
            enter(patch.object(q6, "WeightStore", return_value=nullcontext(store)))
            enter(patch.object(perf, "torch", runtime))
            enter(patch.object(perf, "perf_counter_ns", side_effect=clock))
            enter(patch.object(perf.cli, "verify_bridge_binary", return_value=(bridge, s14.SHA)))
            enter(patch.object(perf.cli, "load_metadata", return_value=(None, None)))
            prompt = enter(patch.object(q6.q5, "build_length_prompt", return_value=ids))
            enter(patch.object(perf.cli, "load_model", load))
            report = self.run_script(args, error)
            prompt.assert_called_once_with(None, 513)
        self.assertEqual(report["initial"], dict(leases=0, children=0, arenas=0, torch_live=0, torch_reserved=0))
        self.assertEqual(report["released"], dict(leases=0, children=0, arenas=2 if fault == "arena" else 0,
                                                  torch_live=0, torch_reserved=int(fault == "reserved")))
        return report, calls

    def test_ab_short_order_warmup_exclusion_and_step_metrics(self):
        report, calls = self.run_ab()
        abba = [False, True, True, False]
        self.assertEqual(calls, abba * 3)
        self.assertIs(report["token_match"], True)
        self.assertIs(report["qsa_cuda_graph"], True)
        self.assertEqual(report["tokens"], list(range(64)))
        self.assertEqual(report["q9_sha256"], "a" * 64)
        self.assertEqual(report["delta_ms"], [-2., -2.])
        self.assertEqual(report["mean_fused_minus_baseline_ms"], -2.)
        self.assertEqual(len(report["rows"]), 8)
        for i, row in enumerate(report["rows"]):
            self.assertEqual((row["cycle"], row["fused"], row["total_ms"]), (i // 4, abba[i % 4], 10.))
            steps = [(10, 8, 7, 9)[i % 4] + j % 3 for j in range(63)]
            self.assertEqual(row["steps_ms"], steps)
            self.assertEqual((row["mean_ms"], row["median_ms"]), (mean(steps), median(steps)))

    def test_ab_short_failures_and_release_checks(self):
        cases = {"digest": (ValueError, "Bridge changed"), "length": (RuntimeError, "513"),
                 "graphs": (RuntimeError, "QSA graphs"), "clock": (ValueError, "finite positive total_ms"),
                 "tokens": (RuntimeError, "Incomplete"), "steps": (RuntimeError, "Incomplete"),
                 "token": (RuntimeError, "Token mismatch"), "reserved": (ValueError, "still reserved"),
                 "arena": (ValueError, "Unreleased")}
        for fault in ("negative", "zero", "nan", "inf", "bool"):
            cases[fault] = (ValueError, "finite positive step_ms")
        for fault, error in cases.items():
            with self.subTest(fault=fault):
                report, calls = self.run_ab(fault, error)
                if fault in ("length", "graphs", "digest"):
                    self.assertFalse(calls)
                if fault not in ("arena", "reserved"):
                    self.assertNotIn("token_match", report)
