"""Measure Q6 long-context QSA empty blocks or compare S1.2/S1.3 arms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import ctypes as C
import json
import math
from pathlib import Path
from statistics import mean, median
from threading import Event
from time import perf_counter_ns
from traceback import clear_frames
from unittest.mock import patch

if __package__:
    from . import qwen4_cli as cli
else:
    import qwen4_cli as cli


FLAGS = ("pooled_view", "fixed_sparse_decode", "chunked_skip_empty")
ARMS = {
    "baseline": (False, False, True),
    "s12": (True, False, True),
    "s12_s13a": (True, True, True),
    "s12_s13ab": (True, True, False),
}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", required=True, choices=("empty-blocks", "ab"))
    parser.add_argument("--length", type=int, required=True, choices=(8192, 16384, 32768),
                        help="Prompt length, capped at 32768 minus generation budget in ab mode")
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--warmup", type=int, choices=(0, 1), default=0)
    parser.add_argument("--arms", default=",".join(ARMS), help="Comma-separated arms, baseline added if absent")
    parser.add_argument("--out", type=Path, required=True, help="New directory for report.json")
    for key in ("model", "config-dir", "dll-dir"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--rehash", action="store_true")
    return parser


def block_counts(total, empty):
    return dict(total_blocks=total, empty_blocks=empty, empty_ratio=empty / total if total else None)


def empty_blocks(model, state, ids, chunk):
    counters = {i: [0, 0] for i in model.qsa}
    with ExitStack() as stack:
        for i, layer in model.qsa.items():
            stack.enter_context(patch.object(layer, "_chunk_stats", counters[i]))
        model.prefill(ids, state, prefill_chunk=chunk)
    return dict(layers={i: block_counts(*counts) for i, counts in counters.items()},
                overall=block_counts(*map(sum, zip(*counters.values()))))


@contextmanager
def nvml_memory():
    """Sample device-wide bytes on Windows without spawning a process per sample."""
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
            return info.used

        yield read
    finally:
        check(lib.nvmlShutdown())


@contextmanager
def measure_memory(cuda, read):
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    stop = Event()
    data = dict(nvml_start=read(), nvml_interval_ms=50)

    def sample():
        peak = data["nvml_start"]
        while not stop.wait(.05):
            peak = max(peak, read())
        return peak

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(sample)
        try:
            yield data
            cuda.synchronize()
        finally:
            stop.set()
        data.update(nvml_end=read(), torch_peak_allocated=cuda.max_memory_allocated(),
                    torch_peak_reserved=cuda.max_memory_reserved())
        data["nvml_sampled_peak"] = max(data["nvml_end"], future.result())


def clock_seconds():
    return perf_counter_ns() / 1e9


def positive(name, value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected finite positive {name}, got {value!r}")
    return value


def change_pct(name, row, base, *, lower_is_better=True):
    ratio = positive(name, row[name]) / positive(name, base[name])
    change = (1 - ratio) * (100 if lower_is_better else -100)
    if not math.isfinite(change):
        raise ValueError(f"Non-finite percentage change for {name}")
    return change


def trial(model, state, ids, args, cuda, read):
    state.reset()
    # Use the engine's own prefill/argmax boundaries and fast decode buffers.
    with measure_memory(cuda, read) as memory:
        with patch("nanovllm.models.qwen4_q6.perf_counter", clock_seconds):
            start = perf_counter_ns()
            result = model.generate(ids, state, max_new_tokens=args.max_new_tokens,
                                    prefill_chunk=args.prefill_chunk, ignore_eos=True)
            total = (perf_counter_ns() - start) / 1e6
    steps = result["decode_step_ms"]
    if len(result["tokens"]) != args.max_new_tokens or len(steps) != args.max_new_tokens - 1:
        raise RuntimeError("Incomplete generation")
    positive("total_ms", total)
    positive("prefill_ms", result["prefill_ms"])
    positive("first_token_ms", result["first_token_ms"])
    for i, step in enumerate(steps):
        positive(f"decode_step_ms[{i}]", step)
    average = positive("decode_mean_ms", mean(steps))
    return dict(tokens=result["tokens"], prefill_ms=result["prefill_ms"], total_ms=total,
                ttft_ms=result["first_token_ms"], decode_step_ms=steps,
                decode_mean_ms=average, decode_median_ms=positive("decode_median_ms", median(steps)),
                decode_tok_s=positive("decode_tok_s", 1000 / average), memory_bytes=memory)


def run_ab(model, state, ids, args, cuda, read, report):
    rows = report["trials"] = []
    report["options"] = {arm: dict(zip(FLAGS, ARMS[arm])) for arm in args.arms}
    for run in range(-args.warmup, args.runs):
        for arm in args.arms:
            for flag, value in report["options"][arm].items():
                setattr(model, flag, value)
            row = trial(model, state, ids, args, cuda, read)
            if run < 0:
                continue
            if arm == "baseline":
                base = row
            matches = [a == b for a, b in zip(row["tokens"], base["tokens"])]
            row.update(arm=arm, run=run + 1, token_matches=matches, exact=all(matches),
                       ttft_improvement_pct=change_pct("ttft_ms", row, base),
                       decode_improvement_pct=change_pct("decode_mean_ms", row, base),
                       throughput_gain_pct=change_pct("decode_tok_s", row, base, lower_is_better=False))
            rows.append(row)
    report["exact"] = all(row["exact"] for row in rows)


def engine(args, report):
    import qwen4_q7 as q7
    q6, torch = q7.q6, q7.torch
    budget = args.max_new_tokens if args.mode == "ab" else 0
    length = min(args.length, cli.Q7_MAX_LEN - budget)
    capacity = length + budget
    settings = q6.config(threads=8, chunk=args.prefill_chunk)
    settings.update(dll_dir=args.dll_dir, max_len=capacity, max_new_tokens=budget)
    opts = argparse.Namespace(**settings)
    path, digest = cli.verify_bridge_binary(args.dll_dir, opts.binary)
    spec, tok = cli.load_metadata(args.config_dir)
    prompt = q7.prompt(tok, length, seed=17)
    ids = prompt["ids"]
    report.update(config=settings, prompt_length=len(ids), prompt_seed=prompt["seed"],
                  dll_path=path, dll_sha256=digest)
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
                if args.mode == "empty-blocks":
                    report.update(empty_blocks(model, state, ids, args.prefill_chunk))
                else:
                    with nvml_memory() as read:
                        run_ab(model, state, ids, args, torch.cuda, read, report)
        except BaseException as exc:
            clear_frames(exc.__traceback__)
            raise
        finally:
            state = model = None
            report["released"] = q6.release(store, backends)
            q6.verify_release(report["released"])


def main(args):
    arms = [name.strip() for name in args.arms.split(",")]
    if len(set(arms)) != len(arms) or set(arms) - ARMS.keys():
        raise ValueError("Expected unique arms from " + ",".join(ARMS))
    args.arms = ["baseline"] + [name for name in arms if name != "baseline"]
    if not 1 <= args.prefill_chunk <= 256 or args.runs < 1:
        raise ValueError("Expected chunk in 1..256 and positive runs")
    if args.mode == "empty-blocks" and args.prefill_chunk == 1:
        raise ValueError("Chunked attention requires at least two query rows")
    if not 2 <= args.max_new_tokens < cli.Q7_MAX_LEN - 2048:
        raise ValueError("Expected at least one decode step and a long prompt")
    cli.resolve_paths(args)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(status="FAIL", mode=args.mode, args=vars(args), clock="perf_counter_ns")
    try:
        engine(args, report)
        report["status"] = "PASS" if report.get("exact", True) else "TOKEN_MISMATCH"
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
