"""Benchmark Q9 token selection, profile its two kernels, or compare 513+64 ABBA."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns
from traceback import clear_frames

if __package__:
    from . import qwen4_cli as cli
    from .qwen4_perf_s12_s13 import positive
else:
    import qwen4_cli as cli
    from qwen4_perf_s12_s13 import positive

import torch
from nanovllm.weights.q9_ops import load_q9_ops

N = 248320


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", required=True, choices=("microbench", "ncu-target", "ab-short"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup-pairs", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=3)
    for key in ("runs", "model", "config-dir", "dll-dir"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--rehash", action="store_true")
    return parser


def reference(x):
    finite = bool(torch.isfinite(x).all())
    token = x.argmax().item()
    return (token if finite else 0), finite


def boundaries(ops):
    checks = 0

    def compare():
        nonlocal checks
        actual = ops.finite_argmax_f32(x)
        expected = reference(x)
        if actual != expected:
            raise RuntimeError(f"n={n}, offset={offset}, case={checks}: {actual} != {expected}")
        checks += 1

    lengths = (1, 2, 3, 4, 5, 255, 256, 257, 1023, 1024, 1025, N, N+1, 262145)
    for n in lengths:
        for offset in (0, 1):
            x = torch.randn(n + offset, device="cuda", dtype=torch.float32)[offset:]
            compare()
            x.fill_(-torch.finfo(torch.float32).max)
            compare()
            x.fill_(1)
            compare()
            x.fill_(-1)
            x[0], x[n//2], x[-1] = 2, 2, 2
            compare()
            x.fill_(0.)
            x[0] = -0.
            compare()
            x.fill_(-0.)
            x[0] = 0.
            compare()
            x.fill_(-1)
            x[-1] = 3
            compare()
            for value in (float("nan"), float("inf"), -float("inf")):
                for pos in sorted({0, n//2, n-1, min(1024, n-1)}):
                    x.fill_(0)
                    x[1 if n > 1 else 0] = 9
                    x[pos] = value
                    compare()
    return dict(lengths=lengths, checks=checks)


def benchmark(fn):
    for _ in range(50):
        fn()
    times = []
    for _ in range(500):
        start = perf_counter_ns()
        fn()
        times.append(positive("elapsed_us", (perf_counter_ns() - start) / 1000))
    # Useful bandwidth counts a single input read, independent of implementation.
    return dict(median_us=median(times), mean_us=mean(times),
                effective_GB_s=N * 4 / (median(times) * 1000))


def standalone(args, ops, report):
    report.update(n=N, q9_path=ops.dll_path, q9_sha256=ops.sha256)
    x = torch.randn(N, device="cuda", dtype=torch.float32)
    workspace = torch.empty(ops.workspace_bytes(N), device="cuda", dtype=torch.uint8)
    out_dev = torch.empty(2, dtype=torch.int64, device="cuda")
    out_cpu = torch.empty(2, dtype=torch.int64, device="cpu", pin_memory=True)

    def fused():
        return ops.finite_argmax_f32(x, workspace=workspace, out_dev=out_dev, out_cpu=out_cpu)

    if args.mode == "ncu-target":
        report.update(warmup=3, iterations=args.iters)
        for _ in range(3 + args.iters):
            if not fused()[1]:
                raise RuntimeError("Unexpected non-finite input")
        torch.cuda.synchronize()
        return
    report.update(warmup=50, iterations=500, boundaries=boundaries(ops))
    if fused() != reference(x):
        raise RuntimeError("Reused buffer mismatch")
    report["baseline"] = benchmark(lambda: reference(x))
    report["fused"] = benchmark(fused)
    report["median_speedup"] = report["baseline"]["median_us"] / report["fused"]["median_us"]


def trials(args, model, state, ids, report):
    if len(ids) != 513 or not model.qsa_cuda_graph:
        raise RuntimeError("Expected 513 prompt tokens and default QSA graphs")
    report.update(qsa_cuda_graph=True, rows=[], delta_ms=[])
    expected = None
    for cycle in range(-args.warmup_pairs, args.pairs):
        means = []
        for enabled in (False, True, True, False):
            state.reset()
            model.fused_finite_argmax = enabled
            start = perf_counter_ns()
            result = model.generate(ids, state, max_new_tokens=64, ignore_eos=True, prefill_chunk=128)
            total = positive("total_ms", (perf_counter_ns() - start) / 1e6)
            tokens = result["tokens"]
            steps = [positive("step_ms", t) for t in result["decode_step_ms"]]
            if len(tokens) != 64 or len(steps) != 63:
                raise RuntimeError("Incomplete generation")
            if expected is None:
                expected = tokens
            if tokens != expected:
                raise RuntimeError(f"Token mismatch in cycle {cycle}, fused={enabled}")
            means.append(mean(steps))
            if cycle >= 0:
                report["rows"].append(dict(cycle=cycle, fused=enabled, total_ms=total,
                                           mean_ms=mean(steps), median_ms=median(steps), steps_ms=steps))
        if cycle >= 0:
            a1, b1, b2, a2 = means
            report["delta_ms"].append(mean((b1, b2)) - mean((a1, a2)))
    report.update(tokens=expected, token_match=True, mean_fused_minus_baseline_ms=mean(report["delta_ms"]),
                  q9_sha256=model._q9_ops.sha256)


def ab_short(args, report):
    import qwen4_q6 as q6
    root = args.runs.resolve().parent if args.runs else q6.q5.deployment()
    cli.resolve_paths(args, root)
    settings = q6.config(threads=8, chunk=128)
    path, digest = cli.verify_bridge_binary(args.dll_dir, settings["binary"])
    spec, tok = cli.load_metadata(args.config_dir)
    ids = q6.q5.build_length_prompt(tok, 513)
    settings.update(dll_dir=args.dll_dir, max_len=1024, max_new_tokens=64)
    opts = argparse.Namespace(**settings)
    report.update(config=settings, dll_path=path, dll_sha256=digest)
    torch.cuda.set_device(0)
    backends = []
    with q6.WeightStore(args.model, rehash=args.rehash) as store:
        report["initial"] = q6.release(store, backends)
        q6.verify_release(report["initial"])
        try:
            with ExitStack() as stack:
                model, cpu, gpu = cli.load_model(stack, store, spec, opts, max_len=1024, threads=8)
                backends.extend((cpu, gpu))
                q6.check(opts.dll_sha256 == digest and opts.dll_path == path, "Bridge changed during load")
                state = model.new_state()
                cli.check_capacity(model, state, 1024)
                trials(args, model, state, ids, report)
        except BaseException as exc:
            clear_frames(exc.__traceback__)
            raise
        finally:
            state = model = None
            report["released"] = q6.release(store, backends)
            q6.verify_release(report["released"])
            q6.check(report["released"]["torch_reserved"] == 0, "CUDA memory still reserved")


def run_standalone(args, report):
    ops = None
    failed = False
    try:
        ops = load_q9_ops(args.dll_dir)
        standalone(args, ops, report)
    except BaseException as exc:
        failed = True
        # Traceback frames retain the input and the reusable CUDA buffers.
        clear_frames(exc.__traceback__)
        raise
    finally:
        try:
            try:
                if ops is not None:
                    ops.close()
            finally:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch_allocated = torch.cuda.memory_allocated()
                report["released"] = dict(torch_live=torch_allocated,
                                          torch_reserved=torch.cuda.memory_reserved())
        except BaseException as cleanup_error:
            if not failed:
                raise
            report["cleanup_error"] = f"{type(cleanup_error).__name__}: {cleanup_error}"
    if any(report["released"].values()):
        raise RuntimeError("CUDA memory still allocated or reserved")


def main(args):
    if args.iters < 1 or args.warmup_pairs < 0 or args.pairs < 1:
        raise ValueError("Expected positive iterations/pairs and nonnegative warmup")
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(status="FAIL", mode=args.mode, args=vars(args), clock="perf_counter_ns")
    try:
        if args.mode == "ab-short":
            ab_short(args, report)
        else:
            run_standalone(args, report)
        report["status"] = "PASS"
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        data = json.dumps(report, indent=2, default=str, allow_nan=False)
        with (args.out / "report.json").open("x", encoding="utf-8") as file:
            file.write(data)
        if args.mode == "microbench":
            print(data)
        print(report["status"], args.out, report.get("released"), flush=True)


if __name__ == "__main__":
    main(build_parser().parse_args())
