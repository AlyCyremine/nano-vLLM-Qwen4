"""S1.4 Q6 dispatch ABBA benchmark and exact-length graph residency scan."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import time
from traceback import clear_frames

if __package__:
    from . import qwen4_cli as cli, qwen4_perf_s0 as s0
else:
    import qwen4_cli as cli
    import qwen4_perf_s0 as s0

MIB = 1 << 20


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", required=True, choices=("ab", "cache-scan"))
    parser.add_argument("--out", type=Path, required=True, help="New directory for report.json")
    parser.add_argument("--cases", default="513,zh,code")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup ABBA cycles per case")
    parser.add_argument("--repeats", type=int, default=5, help="Measured ABBA cycles per case")
    parser.add_argument("--max-tail", type=int, default=128)
    for key in ("runs", "model", "config-dir", "dll-dir"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--rehash", action="store_true")
    return parser


def elapsed(start):
    return (time.perf_counter_ns() - start) / 1e6


def run_ab(args, bench, report):
    cases = report["cases"] = {}
    report.update(order="ABBA", gate_ms=-0.5, timing_scope="_run entry to on_token entry")
    original = bench.model.fast_dispatch
    try:
        for case in args.cases:
            rows = []
            summary = cases[case] = dict(requests=rows)
            for cycle in range(args.warmup + args.repeats):
                phase = "warmup" if cycle < args.warmup else "hot"
                for arm in "ABBA":
                    bench.model.fast_dispatch = arm == "B"
                    row = bench.request(case, phase)
                    row.update(arm=arm, cycle=cycle + 1)
                    rows.append(row)
            summary["tokens_equal"] = all(r["tokens"] == rows[0]["tokens"] for r in rows)
            summary["quality_pass"] = all(r["task_pass"] for r in rows)
            for arm in "AB":
                hot = [r for r in rows if r["arm"] == arm and r["phase"] == "hot"]
                steps = s0.describe([t for r in hot for t in r["decode_step_ms"]])
                if not steps["count"] or steps["min"] <= 0:
                    raise ValueError(f"Missing or invalid decode timings for {case}/{arm}")
                summary[arm] = dict(decode_step_ms=steps, decode_tok_s=1000 / steps["mean"],
                                    request_tok_s=s0.describe([r["decode_tok_s"] for r in hot]))
            baseline = summary["A"]["decode_step_ms"]["median"]
            delta = summary["B"]["decode_step_ms"]["median"] - baseline
            # Allow sub-nanosecond rounding in the difference of two ms medians.
            summary.update(delta_ms=delta, change_pct=100 * delta / baseline,
                           gate_pass=delta <= report["gate_ms"] + 1e-9 and summary["tokens_equal"]
                           and summary["quality_pass"])
    finally:
        bench.model.fast_dispatch = original
    for key in ("tokens_equal", "quality_pass", "gate_pass"):
        report[key] = all(c[key] for c in cases.values())
    if not report["tokens_equal"] or not report["quality_pass"]:
        raise ValueError("Token mismatch or failed task quality")


def sample(cpu, gpu):
    from qwen4_q6 import snapshot
    host, device = cpu.info(), gpu.info()
    mem = snapshot()
    info = s0.gpu_info()
    return dict(cpu_graphs=host["graphs"], gpu_graphs=device["graphs"],
                scratch_peak_bytes=max(host["peak"], device["peak"]),
                working_set=mem["working_set"], process_peak_working_set=mem["process_peak_working_set"],
                host_avail=mem["host"], commit_avail=mem["commit"],
                torch_live=mem["torch_live"], torch_reserved=mem["torch_reserved"],
                gpu_free_mib=info["free_mib"], gpu_used_mib=info["total_mib"] - info["free_mib"],
                temperature_c=info.get("temperature_c"), gpu_error=info.get("error"))


def cache_scan(model, ids, max_tail, read_sample, report):
    if not 1 <= max_tail <= 128 or len(ids) < max_tail:
        raise ValueError("Invalid tail range or undersized prompt")
    state = model.new_state()
    forward = list(range(1, max_tail + 1))
    shuffled = forward.copy()
    random.Random(42).shuffle(shuffled)
    rounds = report["rounds"] = []
    report.update(seed=42, max_tail=max_tail)
    for number, order in enumerate((forward, forward[::-1], shuffled), 1):
        samples = []
        row = dict(round=number, order=order, samples=samples)
        rounds.append(row)
        start = time.perf_counter_ns()
        for index, length in enumerate(order, 1):
            state.reset()
            model.prefill(ids[:length], state, prefill_chunk=128)
            if state.seq_len != length:
                raise ValueError(f"Unexpected sequence length for tail {length}")
            if index in (1, max_tail) or index % 16 == 0:
                duration = elapsed(start)
                samples.append(dict(index=index, tail=length, elapsed_ms=duration, **read_sample()))
        row.update(samples[-1])
        if number > 1:
            prev = rounds[-2]
            # Count changes independently so opposing CPU/GPU deltas cannot cancel.
            report[f"round{number}_graph_delta"] = sum(
                abs(row[k] - prev[k]) for k in ("cpu_graphs", "gpu_graphs"))
    _, before, after = rounds
    report.update(working_set_delta_mib=(after["working_set"] - before["working_set"]) / MIB,
                  commit_delta_mib=(before["commit_avail"] - after["commit_avail"]) / MIB,
                  vram_delta_mib=after["gpu_used_mib"] - before["gpu_used_mib"],
                  graphs_stable=report["round2_graph_delta"] == report["round3_graph_delta"] == 0)


def engine(args, report):
    import qwen4_q6 as q6
    path, digest = cli.verify_bridge_binary(args.dll_dir, s0.STABLE)
    settings = q6.config(policy="static-b", threads=8, chunk=128)
    settings.update(dll_dir=args.dll_dir, max_len=1024)
    opts = argparse.Namespace(**settings)
    report.update(config=settings, dll_path=path, dll_sha256=digest)
    spec, tokenizer = cli.load_metadata(args.config_dir)
    ids = q6.q5.build_length_prompt(tokenizer, 513)
    if args.mode == "ab":
        prompts, refs = q6.q5.frozen_cases(args.runs, tokenizer)
        prompts["513"] = ids
    q6.torch.set_num_threads(1)
    q6.torch.manual_seed(43)
    q6.torch.cuda.set_device(0)
    backends = []
    with q6.WeightStore(args.model, rehash=args.rehash) as store:
        report["initial"] = q6.release(store, backends)
        q6.verify_release(report["initial"])
        try:
            with ExitStack() as stack:
                model, cpu, gpu = cli.load_model(stack, store, spec, opts, max_len=1024, threads=8)
                backends.extend((cpu, gpu))
                q6.check(opts.dll_sha256 == digest and opts.dll_path == path, "Bridge changed during load")
                q6.check(store.leases == 40, "Expected 40 expert leases")
                if args.mode == "ab":
                    opts.fixed_all = False
                    run_ab(args, s0.Experiment(opts, model, tokenizer, prompts, refs), report)
                else:
                    cache_scan(model, ids, args.max_tail, lambda: sample(cpu, gpu), report)
        except Exception as exc:
            clear_frames(exc.__traceback__)
            raise
        finally:
            model = None
            report["released"] = q6.release(store, backends)
            q6.verify_release(report["released"])


def main(args):
    import qwen4_q6 as q6
    args.cases = [name.strip() for name in args.cases.split(",")]
    if len(set(args.cases)) != len(args.cases) or set(args.cases) - {"513", "zh", "code"}:
        raise ValueError("Expected unique cases from 513,zh,code")
    if args.warmup < 0 or args.repeats < 1 or not 1 <= args.max_tail <= 128:
        raise ValueError("Expected warmup >= 0, repeats >= 1, max-tail in 1..128")
    root = args.runs.resolve().parent if args.runs else q6.q5.deployment()
    args.runs = args.runs or root / "runs"
    cli.resolve_paths(args, root)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(mode=args.mode, status="FAIL", args=vars(args), clock="perf_counter_ns")
    try:
        report.update(commit=q6.command("git", "rev-parse", "HEAD"),
                      dirty=bool(q6.command("git", "status", "--porcelain")),
                      gpu_initial=s0.gpu_info())
        engine(args, report)
        report["status"] = "PASS" if report.get("gate_pass", report.get("graphs_stable")) else "GATE_MISSED"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["gpu_final"] = s0.gpu_info()
        with (args.out / "report.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, default=str, allow_nan=False)


if __name__ == "__main__":
    main(build_parser().parse_args())
