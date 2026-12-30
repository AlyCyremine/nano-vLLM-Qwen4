"""Compare Q6 QSA segmented CUDA graphs or record five hot decode steps."""
import argparse
from contextlib import ExitStack, contextmanager
import ctypes as C
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns
from traceback import clear_frames
from unittest.mock import patch

if __package__:
    from . import qwen4_cli as cli
    from .qwen4_perf_s12_s13 import measure_memory, positive
else:
    import qwen4_cli as cli
    from qwen4_perf_s12_s13 import measure_memory, positive


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", required=True, choices=("ab-short", "ab-long", "boundary", "nsys-capture"))
    parser.add_argument("--out", type=Path, required=True, help="New directory for report.json")
    parser.add_argument("--warmup-pairs", type=int, default=1, help="Warmup ABBA cycles per short case")
    parser.add_argument("--pairs", type=int, default=3, help="Measured ABBA cycles per short case")
    parser.add_argument("--length", type=int, default=32768, choices=(8192, 16384, 32768),
                        help="Long prompt size, capped to leave generation space in the 32K slot")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Long generation budget")
    parser.add_argument("--qsa-cuda-graph", action="store_true", help="Enable graphs in nsys-capture")
    for key in ("runs", "model", "config-dir", "dll-dir"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--rehash", action="store_true")
    return parser


@contextmanager
def nvml_reader():
    class Memory(C.Structure):
        _fields_ = [(key, C.c_ulonglong) for key in ("total", "free", "used")]

    def check(code):
        if code:
            raise RuntimeError(f"NVML error {code}")

    lib = C.CDLL("nvml.dll")
    handle = C.c_void_p()
    check(lib.nvmlInit_v2())
    try:
        check(lib.nvmlDeviceGetHandleByIndex_v2(0, C.byref(handle)))

        def read():
            info = Memory()
            check(lib.nvmlDeviceGetMemoryInfo(handle, C.byref(info)))
            return info.used, info.free

        yield read
    finally:
        check(lib.nvmlShutdown())


@contextmanager
def memory_sample(cuda, read):
    low = None

    def used():
        nonlocal low
        size, free = read()
        low = free if low is None else min(low, free)
        return size

    with measure_memory(cuda, used) as memory:
        yield memory
    memory.update(nvml_min_free=low, min_free_mib=low / 2**20, headroom_pass=low >= 1280 * 2**20)


def counts(model):
    if len(model.qsa) != 10:
        raise ValueError("Expected ten QSA layers")
    return {i: dict(captures=m.cuda_graph_captures, replays=m.cuda_graph_replays)
            for i, m in model.qsa.items()}


def stats(steps):
    average = positive("mean_ms", mean(steps))
    return dict(count=len(steps), median_ms=positive("median_ms", median(steps)),
                mean_ms=average, tok_s=positive("tok_s", 1000 / average))


def request(model, state, ids, budget, enabled, *, boundary=False, nvtx=None):
    state.reset()
    model.qsa_cuda_graph = enabled
    before = counts(model)
    seen = 0
    active = False

    def on_token(_):
        # Token zero is prefill. Enter after decode 4 and leave after decode 9.
        nonlocal seen, active
        seen += 1
        if seen == 5:
            nvtx.range_push("capture_window")
            active = True
        elif seen == 10:
            nvtx.range_pop()
            active = False

    start = perf_counter_ns()
    seed = None
    if boundary:
        logits = model.prefill(ids, state, prefill_chunk=128)
        seed = logits[0].argmax().item()
        logits = None
        ids = [seed]
    try:
        result = model.generate(ids, state, max_new_tokens=budget, prefill_chunk=128,
                                ignore_eos=True, on_token=on_token if nvtx is not None else None)
    finally:
        if active:
            nvtx.range_pop()
    total = positive("total_ms", (perf_counter_ns() - start) / 1e6)
    steps = result["decode_step_ms"]
    if (len(result["tokens"]) != budget or len(steps) != budget - 1
            or (nvtx is not None and seen != budget)):
        raise RuntimeError("Incomplete generation")
    for i, step in enumerate(steps):
        positive(f"step {i}", step)
    # A one-row final prefill chunk (including 513 % 128) also runs the graph.
    expected = budget - 1 + (len(ids) % 128 == 1) if enabled else 0
    after = counts(model)
    for i, row in after.items():
        if (row["captures"] != max(before[i]["captures"], int(enabled))
                or row["replays"] != before[i]["replays"] + expected):
            raise RuntimeError(f"Unexpected graph counts at {i}: {before[i]} -> {row}, expected +{expected}")
    if boundary and (state.seq_len != 2054 or any(v["captures"] != int(enabled)
                                                 or v["replays"] != expected for v in after.values())):
        raise RuntimeError("Invalid boundary cursor or graph reuse")
    return dict(qsa_cuda_graph=enabled, tokens=result["tokens"], boundary_seed=seed,
                layers=after, replays_per_layer=expected, total_ms=total,
                prefill_ms=positive("prefill_ms", result["prefill_ms"]),
                ttft_ms=positive("first_token_ms", result["first_token_ms"]),
                decode_step_ms=steps, **stats(steps))


def run_case(args, model, state, ids, budget, cuda, read, case):
    rows = case["requests"] = []
    short = args.mode == "ab-short"
    order = "ABBA" if short else "AB"
    warmup, pairs = (args.warmup_pairs, args.pairs) if short else (0, 1)
    for cycle in range(-warmup, pairs):
        for arm in order:
            with memory_sample(cuda, read) as memory:
                row = request(model, state, ids, budget, arm == "B", boundary=args.mode == "boundary")
            row.update(arm=arm, warmup=cycle < 0, cycle=cycle + 1, memory_bytes=memory)
            rows.append(row)
            row["token_matches"] = [a == b for a, b in zip(rows[0]["tokens"], row["tokens"])]
            if not all(row["token_matches"]) or row["boundary_seed"] != rows[0]["boundary_seed"]:
                raise ValueError(f"Token mismatch in {arm}, cycle {cycle + 1}")
    case.update(exact=True, order=order, prompt_length=len(ids))
    for arm in "AB":
        hot = [r for r in rows if r["arm"] == arm and not r["warmup"]]
        summary = case[arm] = dict(samples=len(hot), **stats([t for r in hot for t in r["decode_step_ms"]]))
        if args.mode == "ab-long":
            summary["step_2_plus"] = stats(hot[0]["decode_step_ms"][2:])
    case["delta_B_minus_A"] = {key: case["B"][key] - case["A"][key]
                               for key in ("median_ms", "mean_ms", "tok_s")}


def run_trials(args, model, state, prompts, budget, cuda, report):
    with patch("nanovllm.models.qwen4_q6.perf_counter", lambda: perf_counter_ns() / 1e9):
        if args.mode == "nsys-capture":
            ids = prompts["513"]
            report["warmup"] = request(model, state, ids, 16, args.qsa_cuda_graph)
            report["capture"] = request(model, state, ids, 12, args.qsa_cuda_graph, nvtx=cuda.nvtx)
            return
        cases = report["cases"] = {}
        with nvml_reader() as read:
            for name, ids in prompts.items():
                cases[name] = {}
                run_case(args, model, state, ids, budget, cuda, read, cases[name])
        memory = [r["memory_bytes"] for case in cases.values() for r in case["requests"]]
        report.update(exact=True, nvml_peak_bytes=max(m["nvml_sampled_peak"] for m in memory),
                      min_free_mib=min(m["min_free_mib"] for m in memory),
                      headroom_pass=all(m["headroom_pass"] for m in memory))


def engine(args, report):
    import qwen4_q7 as q7
    q6, torch = q7.q6, q7.torch
    settings = q6.config(threads=8, chunk=128)
    path, digest = cli.verify_bridge_binary(args.dll_dir, settings["binary"])
    spec, tok = cli.load_metadata(args.config_dir)
    if args.mode in ("ab-long", "boundary"):
        boundary = args.mode == "boundary"
        budget = 8 if boundary else args.max_new_tokens
        length = 2046 if boundary else min(args.length, cli.Q7_MAX_LEN - budget)
        capacity = 8192 if boundary else length + budget
        prompts = {str(length): q7.prompt(tok, length, seed=17)["ids"]}
    else:
        capacity, budget = 1024, 64 if args.mode == "ab-short" else 16
        prompts = {"513": q6.q5.build_length_prompt(tok, 513)}
        if args.mode == "ab-short":
            frozen, _ = q6.q5.frozen_cases(args.runs, tok)
            prompts.update({name: frozen[name] for name in ("zh", "code")})
    settings.update(dll_dir=args.dll_dir, max_len=capacity, max_new_tokens=budget)
    opts = argparse.Namespace(**settings)
    report.update(config=settings, dll_path=path, dll_sha256=digest)
    torch.cuda.set_device(0)
    backends = []
    with q6.WeightStore(args.model, rehash=args.rehash) as store:
        report["initial"] = q6.release(store, backends)
        q6.verify_release(report["initial"])
        try:
            with ExitStack() as stack:
                model, cpu, gpu = cli.load_model(stack, store, spec, opts, max_len=capacity, threads=8)
                backends.extend((cpu, gpu))
                q6.check(opts.dll_sha256 == digest and opts.dll_path == path, "Bridge changed during load")
                q6.check(store.leases == 40 and len(model.qsa) == 10, "Invalid Q6 topology")
                state = model.new_state()
                cli.check_capacity(model, state, capacity)
                run_trials(args, model, state, prompts, budget, torch.cuda, report)
        except BaseException as exc:
            clear_frames(exc.__traceback__)
            raise
        finally:
            state = model = None
            report["released"] = q6.release(store, backends)
            q6.verify_release(report["released"])
            q6.check(report["released"]["torch_reserved"] == 0, "CUDA memory still reserved")


def main(args):
    if args.warmup_pairs < 0 or args.pairs < 1:
        raise ValueError("Expected nonnegative warmup and positive pairs")
    if args.mode == "ab-long" and not 4 <= args.max_new_tokens < cli.Q7_MAX_LEN - 2048:
        raise ValueError("Expected at least three decode steps and a long prompt")
    if args.qsa_cuda_graph and args.mode != "nsys-capture":
        raise ValueError("--qsa-cuda-graph is for nsys-capture only")
    import qwen4_q6 as q6
    root = args.runs.resolve().parent if args.runs else q6.q5.deployment()
    args.runs = args.runs or root / "runs"
    cli.resolve_paths(args, root)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(status="FAIL", mode=args.mode, args=vars(args), clock="perf_counter_ns")
    try:
        engine(args, report)
        report["status"] = "HEADROOM_MISSED" if report.get("headroom_pass") is False else "PASS"
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        data = json.dumps(report, indent=2, default=str, allow_nan=False)
        with (args.out / "report.json").open("x", encoding="utf-8") as file:
            file.write(data)
        print(report["status"], args.out, flush=True)


if __name__ == "__main__":
    main(build_parser().parse_args())
