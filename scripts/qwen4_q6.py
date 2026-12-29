"""Q6 Windows single-slot profiles, controlled comparisons and stability runs."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import ctypes as C
import gc
from itertools import cycle
import json
import math
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter
from traceback import clear_frames
from types import SimpleNamespace
from unittest.mock import patch

import torch

import qwen4_q5 as q5
from qwen4_q5 import cli, check, snapshot
from nanovllm.engine.memory_plan import MIB
from nanovllm.weights.q6_bridge import Q6PackedBank, plan_q6_memory
from nanovllm.weights.manifest import LOCK, REV, WeightStore

DLL_HASHES = cli.BRIDGE_SHA256.copy()
POLICIES = ("static-b", "static-gpu-layers", "dynamic-cache")
LENGTHS = (32, 128, 513, 960)
METRICS = ("total_ms", "ttft_ms", "first_text_ms", "prefill_ms",
           "prefill_tok_s", "decode_tok_s")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("profile", "e2", "e3", "e4", "stability", "all"),
                        default="all")
    parser.add_argument("--include-stability", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    for name in ("runs", "model", "config-dir", "dll-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--rehash", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--duration-s", type=float, default=900)
    parser.add_argument("--policy", choices=POLICIES, default="static-b")
    parser.add_argument("--cache-mib", type=int, default=0)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--prefill-chunk", type=int)
    return parser


def validate(args):
    check(args.repeats >= 1, "--repeats must be positive")
    check(math.isfinite(args.duration_s) and args.duration_s > 0, "Invalid --duration-s")
    check(args.threads is None or 1 <= args.threads <= 64, "Expected 1..64 threads")
    check(args.prefill_chunk is None or 1 <= args.prefill_chunk <= 256, "Expected chunk 1..256")
    check(args.cache_mib == 0 if args.policy == "static-b" else 1 <= args.cache_mib <= 2048,
          "Invalid policy/cache combination")
    check(not args.include_stability or args.stage == "all", "--include-stability requires all")


def command(*argv):
    return subprocess.check_output(argv, text=True, cwd=cli.REPO).strip()


def preflight(args, store, report):
    hashes = {name: q5.digest((args.dll_dir / name).read_bytes()) for name in DLL_HASHES}
    report["dll_sha256"] = hashes
    check(hashes == DLL_HASHES, "Bridge SHA-256 mismatch")
    lock = json.loads((args.runs / "q3/verification.json").read_bytes())
    check(lock["accepted"] == lock["control"] == hashes["q3_bridge.dll"]
          and lock["rev"] == REV and lock["sha256"] == [item[-1] for item in LOCK]
          and len(store.maps) == 2 and len(store.tensors) == lock["tensors"] == 912,
          "Q3 model lock mismatch")
    store.ple_config()
    spec, tokenizer = cli.load_metadata(args.config_dir)
    check(spec.layers == ("GDN", "GDN", "GDN", "QSA") * 10 and spec.ple_indices == (1,),
          "Qwen4 topology")
    prompts, refs = q5.frozen_cases(args.runs, tokenizer)
    prompts.update({size: q5.build_length_prompt(tokenizer, size) for size in LENGTHS})
    report.update(model_revision=REV, model_sha256=lock["sha256"], inputs_sha256=q5.INPUTS_SHA,
                  reference_sha256=q5.digest((args.runs / "q1/windows/summary.json").read_bytes()),
                  input_lengths={key: len(ids) for key, ids in prompts.items()})
    return spec, tokenizer, prompts, refs


def config(policy="static-b", cache_mib=0, threads=8, chunk=128, *, engine="q6", fast=True):
    return dict(engine_mode=engine, binary=engine + "_bridge.dll", expert_policy=policy,
                cache_mib=cache_mib, threads=threads, prefill_chunk=chunk,
                no_fast_qsa=not fast, max_len=1024, max_new_tokens=64)


def release(store, backends):
    gc.collect()
    torch.cuda.synchronize()
    # PyTorch 2.9 keeps a live cuBLAS workspace even after all model tensors die.
    clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear_workspaces is not None:
        clear_workspaces()
    torch.cuda.empty_cache()
    if not store.leases and hasattr(C, "windll"):
        # Return clean read-only mmap pages to Windows Standby so subsequent
        # in-process sessions see realistic available RAM without losing warmth.
        k = C.windll.kernel32
        k.GetCurrentProcess.restype = C.c_void_p
        k.SetProcessWorkingSetSize.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t]
        k.SetProcessWorkingSetSize(C.c_void_p(k.GetCurrentProcess()), C.c_size_t(-1), C.c_size_t(-1))
    return dict(snapshot(), leases=store.leases, children=sum(len(b.children) for b in backends),
                arenas=sum(bool(b.arena) for b in backends))


def verify_release(data):
    check(not any(data[k] for k in ("leases", "children", "arenas", "torch_live")),
          f"Unreleased resources: {data}")


def moe_totals(rows):
    totals = {key: sum(row[key] for row in rows) for key in rows[0] if key != "hit_rate"}
    lookups = totals["hits"] + totals["misses"]
    totals["hit_rate"] = totals["hits"] / lookups if lookups else None
    return totals


def record_preload(stack, group):
    # Preload occurs inside from_resident, before the first timed request.
    original = Q6PackedBank.preload_experts
    stats = []

    def preload(bank, *args, **kwargs):
        result = original(bank, *args, **kwargs)
        stats.append(result)
        return result

    stack.enter_context(patch.object(Q6PackedBank, "preload_experts", preload))
    stack.callback(lambda: group.update(preload=moe_totals(stats)) if stats else None)


def instrument(stack, model, events, stats):
    """Q5 exposes synchronized wall times. Add stream intervals locally to this model."""
    def timed(obj, attr, label):
        call = getattr(obj, attr)

        def measured(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            value = call(*args, **kwargs)
            end.record()
            events[label].append((start, end))
            return value

        stack.enter_context(patch.object(obj, attr, measured))

    if hasattr(model, "blocks"):
        for attr in ("embed_fn", "head_mix_fn", "lm_head_fn"):
            timed(model, attr, attr + "_ms")
        for index, block in enumerate(model.blocks):
            if block.ple is not None:
                timed(block.ple, "forward", "ple_ms")
            timed(block.mixer, "forward", "qsa_ms" if index % 4 == 3 else "gdn_ms")
            timed(block.hc_attn, "mix", "hc_mix_ms")
            timed(block.hc_ffn, "mix", "hc_mix_ms")
            timed(block, "moe", "moe_ms")
    else:
        # E2 needs cache counters without enabling event timing on the throughput path.
        def collect(call):
            def measured(*args, **kwargs):
                result = call(*args, **kwargs)
                stats.append(result[1])
                return result
            return measured

        for attr in ("gdn_moe_layer", "qsa_post_moe_layer"):
            stack.enter_context(patch.object(model.bank, attr, collect(getattr(model.bank, attr))))


def summarize(rows):
    result = {"count": len(rows)}
    for key in METRICS:
        values = [row[key] for row in rows if row[key] is not None]
        if values:
            result[key] = dict(median=median(values), slowest=min(values) if key.endswith("_s")
                               else max(values))
    return result


def select_e2_winner(groups):
    """Return the recommended and fastest-decode configs without mutating the report."""
    passed, repeatable = [], []
    for group in groups:
        if group["status"] != "PASS":
            continue
        requests = group.get("requests", ())
        if any(r.get("phase") == "quality" and not r.get("task_pass") for r in requests):
            continue
        passed.append(group)
        outputs = {tuple(r["tokens"]) for r in requests if r.get("phase") == "measure"}
        if len(outputs) == 1:
            repeatable.append(group)
    check(passed, "No valid E2 policy")

    def decode(group):
        return group["summary"]["decode_tok_s"]["median"]

    def rank(group):
        summary = group["summary"]
        return (summary.get("total_ms", {}).get("median", math.inf),
                summary.get("ttft_ms", {}).get("median", math.inf), -decode(group))

    winner = min(repeatable or passed, key=rank)
    fastest = max(passed, key=decode)
    return winner["config"], fastest["config"]


class Benchmark:
    def __init__(self, args, store, report):
        self.args = args
        self.store = store
        self.report = report
        self.spec, self.tokenizer, self.prompts, self.refs = preflight(args, store, report)
        self.events = defaultdict(list)
        self.stats = []

    @contextmanager
    def session(self, stage, settings):
        group = dict(config=settings, status="FAIL", requests=[])
        self.report["stages"].setdefault(stage, []).append(group)
        print(stage, settings, flush=True)
        opts = SimpleNamespace(**settings, dll_dir=self.args.dll_dir)
        backends = []
        self.group = group
        group["initial"] = release(self.store, backends)
        verify_release(group["initial"])
        started = perf_counter()
        try:
            with ExitStack() as stack:
                if opts.engine_mode == "q6":
                    plan_q6_memory(self.store, None, group["initial"], length=opts.max_len,
                                   expert_policy=opts.expert_policy, cache_mib=opts.cache_mib)
                with ExitStack() as loading:
                    if opts.expert_policy == "static-gpu-layers":
                        record_preload(loading, group)
                    self.model, cpu, gpu = cli.load_model(stack, self.store, self.spec, opts,
                                                          threads=opts.threads)
                backends.extend((cpu, gpu))
                self.state = self.model.new_state()
                group["load_s"] = perf_counter() - started
                check(self.store.leases == 40, "Expected 40 expert leases")
                if opts.engine_mode == "q6":
                    layers = self.model.gpu_layers
                    if layers:
                        backends.append(self.model.experts[layers[0]].backend)
                    group.update(gpu_layers=layers, gpu_layer_count=len(layers),
                                 gpu_expert_bytes=self.model.gpu_expert_bytes,
                                 expert_slots=self.model.expert_slots)
                if stage == "e2" or (stage == "profile" and opts.engine_mode == "q5"):
                    instrument(stack, self.model, self.events, self.stats)
                group["resident"] = snapshot()
                yield group
                group["arenas"] = [backend.info() for backend in backends]
                group["scratch_peak_bytes"] = max(arena["peak"] for arena in group["arenas"])
                group["status"] = "PASS" if all(r["task_pass"] for r in group["requests"]) else "FAIL"
        except Exception as exc:
            group["error"] = f"{type(exc).__name__}: {exc}"
            group.setdefault("load_s", perf_counter() - started)
            # Failed forward/load frames can retain CUDA tensors until the outer handler runs.
            clear_frames(exc.__traceback__)
            raise
        finally:
            self.state = self.model = None
            self.events.clear()
            self.stats.clear()
            group["released"] = release(self.store, backends)
            verify_release(group["released"])

    def request(self, name, phase, *, fixed=False):
        ids = self.prompts[name]
        self.stats.clear()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        row = cli.run_request(self.model, self.tokenizer, self.state, ids, ignore_eos=fixed,
                              prefill_chunk=self.group["config"]["prefill_chunk"])
        elapsed = (perf_counter() - started) * 1000
        row.update(case=name, phase=phase, total_ms=elapsed, ttft_ms=row["first_token_ms"],
                   prefill_tok_s=len(ids) * 1000 / row["prefill_ms"],
                   torch_peak_live=torch.cuda.max_memory_allocated(),
                   torch_peak_reserved=torch.cuda.max_memory_reserved(),
                   task_pass=bool(row["tokens"]) and (not fixed or len(row["tokens"]) == 64))
        self.group["requests"].append(row)
        if name in self.refs and not fixed:
            q5.evaluate(name, row, self.refs[name])
        if self.stats:
            row["moe"] = moe_totals(self.stats)
        row["memory"] = snapshot()
        return row

    def profile(self):
        for engine, fast in (("q5", False), ("q6", False), ("q6", True)):
            with self.session("profile", config(engine=engine, fast=fast)) as group:
                for i in range(self.args.repeats + 1):
                    self.state.reset()
                    self.events.clear()
                    torch.cuda.reset_peak_memory_stats()
                    started = perf_counter()
                    logits, timings = self.model.prefill(self.prompts[128], self.state, profile=True)
                    torch.cuda.synchronize()
                    elapsed = (perf_counter() - started) * 1000
                    stats = timings.pop("moe_stats")
                    total_ms = timings.pop("total_ms")
                    reads = timings.pop("ple_reads")
                    size = timings.pop("read_bytes")
                    if engine == "q5":
                        events = {key: sum(a.elapsed_time(b) for a, b in pairs)
                                  for key, pairs in self.events.items()}
                    else:
                        events = timings
                    group["requests"].append(dict(
                        phase="cold" if not i else "hot", case=128, total_ms=total_ms,
                        wall_ms=elapsed, cuda_ms=events, q5_wall_ms=timings if engine == "q5" else None,
                        moe=moe_totals(stats), ple_reads=reads, read_bytes=size,
                        top1=logits.argmax().item(), task_pass=True,
                        torch_peak_live=torch.cuda.max_memory_allocated(), memory=snapshot()))
                    del logits
                group["hot_median_ms"] = median(r["total_ms"] for r in group["requests"][1:])

    def measure(self, name):
        phase = "first" if self.group["requests"] else "cold"
        cold = self.request(name, phase, fixed=True)
        self.request(name, "warmup", fixed=True)
        rows = [self.request(name, "measure", fixed=True) for _ in range(self.args.repeats)]
        summary = summarize(rows)
        if "moe" in cold:
            summary["moe"] = moe_totals([row["moe"] for row in rows])
        return summary

    def e2(self):
        for policy in POLICIES:
            for size in ((0,) if policy == "static-b" else (512, 1024, 1536)):
                try:
                    with self.session("e2", config(policy, size)) as group:
                        group["summary"] = self.measure("zh")
                        for name in ("math", "block"):
                            self.request(name, "quality")
                except (MemoryError, RuntimeError) as exc:
                    # The native bridges report allocation failures as RuntimeError.
                    if not isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError)) and str(exc) not in (
                            "allocation failure", "scratch allocation", "pinned host alloc failed"):
                        raise
                    self.group["failure_kind"] = "memory"
        winner, fastest = select_e2_winner(self.report["stages"]["e2"])
        self.report.update(e2_winner=winner, e2_fastest_decode=fastest)
        return winner

    def e3(self, selected):
        self.report.update(e3_status="FAIL", e3_winner=None, e3_selected=None)
        policy, size = selected["expert_policy"], selected["cache_mib"]
        for threads in (6, 8, 12):
            with self.session("e3_threads", config(policy, size, threads)) as group:
                group["summary"] = self.measure("zh")
        passed = [g for g in self.report["stages"]["e3_threads"] if g["status"] == "PASS"]
        if not passed:
            return None
        winner = max(passed, key=lambda g: g["summary"]["decode_tok_s"]["median"])
        threads = self.args.threads or winner["config"]["threads"]
        for chunk in (64, 128, 256):
            with self.session("e3_chunks", config(policy, size, threads, chunk)) as group:
                group["summary"] = {n: self.measure(n) for n in (513, 960)}
        passed = [g for g in self.report["stages"]["e3_chunks"] if g["status"] == "PASS"]
        if not passed:
            return None
        winner = min(passed, key=lambda g: sum(s["ttft_ms"]["median"] for s in g["summary"].values()))
        selected = config(policy, size, threads, self.args.prefill_chunk or winner["config"]["prefill_chunk"])
        self.report.update(e3_status="PASS", e3_winner=winner["config"], e3_selected=selected)
        return selected

    def e4(self, selected):
        reference = {}
        for name, row in self.refs.items():
            seconds = row["total_s"] - row["first_s"]
            reference[name] = dict(ttft_ms=row["first_s"] * 1000, total_ms=row["total_s"] * 1000,
                                   decode_tok_s=(len(row["tokens"]) - 1) / seconds
                                   if len(row["tokens"]) > 1 and seconds > 0 else None)
        self.report["llama_static_b"] = reference
        for settings in (config(engine="q5", fast=False), selected):
            with self.session("e4", settings) as group:
                for name in q5.CASES:
                    row = self.request(name, "quality")
                    if row["first_diff"] is not None:
                        row["replay"] = q5.replay(self.model, self.state, self.prompts[name],
                                                  self.refs[name]["tokens"], row["first_diff"])
                group["quality_passed"] = sum(row["task_pass"] for row in group["requests"])
                for size in LENGTHS:
                    self.request(size, "length", fixed=True)
        baseline, candidate = self.report["stages"]["e4"]
        self.report["e4_comparison"] = {
            a["case"]: dict(first_diff=q5.first_diff(a["tokens"], b["tokens"]),
                            ttft_ratio=b["ttft_ms"] / a["ttft_ms"],
                            decode_ratio=b["decode_tok_s"] / a["decode_tok_s"]
                            if a["decode_tok_s"] and b["decode_tok_s"] else None)
            for a, b in zip(baseline["requests"], candidate["requests"])
        }

    def stability(self, selected):
        with self.session("stability", selected) as group:
            group["samples"] = samples = []
            started = perf_counter()
            with sampling(samples, started):
                for name in cycle(("math", "block", "zh", 128, 513, 960)):
                    elapsed = perf_counter() - started
                    if elapsed >= self.args.duration_s and group["requests"]:
                        break
                    row = self.request(name, "stress", fixed=isinstance(name, int))
                    row["start_s"] = elapsed
                    row["end_s"] = perf_counter() - started
            rows = group["requests"]
            group["elapsed_s"] = perf_counter() - started
            group["pass_rate"] = sum(r["task_pass"] for r in rows) / len(rows)
            group["peak"] = dict(working_set=max(s["working_set"] for s in samples),
                                 vram_used=max(s["vram_used"] for s in samples),
                                 torch_live=max(r["torch_peak_live"] for r in rows),
                                 page_faults=samples[-1]["page_faults"] - samples[0]["page_faults"])
            group["drift"] = drift(rows)
            group["coverage"] = sorted({str(r["case"]) for r in rows})
            group["full_duration"] = self.args.duration_s >= 900

    def run(self):
        args = self.args
        settings = config(args.policy, args.cache_mib, args.threads or 8, args.prefill_chunk or 128)
        if args.stage in ("profile", "all"):
            self.profile()
        if args.stage in ("e2", "all"):
            settings = self.e2()
        if args.stage in ("e3", "all"):
            settings = self.e3(settings)
            if settings is None:
                return
        if args.stage in ("e4", "all"):
            self.e4(settings)
        if args.stage == "stability" or args.include_stability:
            self.stability(settings)


def drift(rows):
    """Compare disjoint first and last quarters of each workload, excluding cold starts."""
    result = {}
    for name in dict.fromkeys(row["case"] for row in rows):
        values = [row for row in rows if row["case"] == name][1:]
        if len(values) < 2:
            continue
        count = max(1, len(values) // 4)
        first, last = summarize(values[:count]), summarize(values[-count:])
        result[name] = dict(first=first, last=last, change_pct={
            key: 100 * (last[key]["median"] / first[key]["median"] - 1)
            for key in METRICS if key in first and key in last and first[key]["median"]
        })
    return result


def sample(started):
    # PROCESS_MEMORY_COUNTERS.PageFaultCount counts process faults, including soft faults.
    counters = (C.c_uint32 * (2 + 8 * C.sizeof(C.c_size_t) // 4))()
    counters[0] = C.sizeof(counters)
    kernel = C.windll.kernel32
    kernel.GetCurrentProcess.restype = C.c_void_p
    check(C.windll.psapi.GetProcessMemoryInfo(C.c_void_p(kernel.GetCurrentProcess()),
                                             C.byref(counters), C.sizeof(counters)), "Page faults")
    used, temp = command("nvidia-smi", "-i", "0", "--query-gpu=memory.used,temperature.gpu",
                         "--format=csv,noheader,nounits").split(",")
    return dict(snapshot(), elapsed_s=perf_counter() - started, page_faults=counters[1],
                vram_used=int(used) * MIB, temperature_c=int(temp))


@contextmanager
def sampling(samples, started):
    stop = Event()
    errors = []

    def poll():
        try:
            while not stop.wait(1):
                samples.append(sample(started))
        except Exception as exc:
            errors.append(exc)

    samples.append(sample(started))
    worker = Thread(target=poll)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        samples.append(sample(started))
    if errors:
        raise errors[0]


def main(args):
    validate(args)
    args.out.mkdir(parents=True, exist_ok=True)
    check(not any(args.out.iterdir()), f"Nonempty output directory: {args.out}")
    root = args.runs.resolve().parent if args.runs else q5.deployment()
    args.runs = args.runs or root / "runs"
    cli.resolve_paths(args, root)
    report = dict(status="FAIL", stages={}, args=vars(args), python=sys.version,
                  platform=platform.platform(), torch=str(torch.__version__), cuda=torch.version.cuda)
    with (args.out / "summary.json").open("x", encoding="utf-8") as log:
        try:
            report.update(commit=command("git", "rev-parse", "HEAD"),
                          dirty=bool(command("git", "status", "--porcelain")),
                          gpu=torch.cuda.get_device_name(0),
                          driver=command("nvidia-smi", "-i", "0", "--query-gpu=driver_version",
                                         "--format=csv,noheader"))
            torch.set_num_threads(1)
            torch.manual_seed(43)
            torch.cuda.set_device(0)
            with WeightStore(args.model, rehash=args.rehash) as store:
                bench = Benchmark(args, store, report)
                try:
                    bench.run()
                finally:
                    report["released"] = release(store, [])
                    verify_release(report["released"])
            failed = [stage for stage, groups in report["stages"].items()
                      if any(g["status"] != "PASS" for g in groups)]
            report["failed_stages"] = failed
            partial = {"e2"}
            if report.get("e3_status") == "PASS":
                partial.update(("e3_threads", "e3_chunks"))
            check(not set(failed) - partial, f"Failed stages: {failed}")
            report["status"] = "PARTIAL" if failed else "PASS"
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            json.dump(report, log, default=str, ensure_ascii=False, indent=2, allow_nan=False)
    print(report["status"], flush=True)


if __name__ == "__main__":
    main(build_parser().parse_args())
