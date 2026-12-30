"""S0.1 single-slot Q6 baseline, isolated GGML Graph A/B and handoff ledger."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median, fmean
import subprocess
import sys
from time import perf_counter_ns
from traceback import clear_frames
from unittest.mock import patch

import qwen4_cli as cli

STABLE = "q6_bridge.dll"
PROFILE = "q6_profile_bridge.dll"
DISABLE = "GGML_CUDA_DISABLE_GRAPHS"
DEBUG = "GGML_CUDA_GRAPH_DEBUG"


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--mode", choices=("baseline", "graph-ab", "handoff-profile", "all"),
                   required=True)
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--cases", default="513,zh,code")
    p.add_argument("--fixed-all", action="store_true")
    for key, value in (("repeats", 5), ("warmup", 2), ("max-len", 1024),
                       ("threads", 8), ("prefill-chunk", 128)):
        p.add_argument("--" + key, type=int, default=value)
    cli.add_paths(p, binary=None)
    p.add_argument("--runs", type=Path, help="Frozen Q1 inputs and references")
    p.add_argument("--allow-unverified-binary", action="store_true")
    return p


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def gpu_info():
    try:
        data = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=10, stderr=subprocess.PIPE)
        free, total, temp = map(int, data.strip().split(","))
        return dict(free_mib=free, total_mib=total, temperature_c=temp)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        info = dict(error=str(exc))
        torch = sys.modules.get("torch")
        if torch and torch.cuda.is_initialized():
            try:
                free, total = torch.cuda.mem_get_info(0)
                info.update(free_mib=free / 2**20, total_mib=total / 2**20)
            except RuntimeError:
                pass
        return info


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return dict(count=0, median=None, mean=None, min=None, max=None)
    return dict(count=len(values), median=median(values), mean=fmean(values),
                min=min(values), max=max(values))


def summarize(rows):
    result = {k: describe(r[k] for r in rows)
              for k in ("prefill_ms", "first_token_ms", "decode_tok_s", "total_ms")}
    result["decode_step_ms"] = describe(t for r in rows for t in r["decode_step_ms"])
    result["task_pass"] = all(r["task_pass"] for r in rows)
    return result


def shares(parts):
    # Assign only floating point roundoff to the last bucket.
    total = math.fsum(parts.values())
    result = {k: v * 100 / total for k, v in parts.items()}
    last = next(reversed(result))
    result[last] = 100.0 - sum(list(result.values())[:-1])
    return result


@contextmanager
def probes(model):
    """Rebind the inner bank.linear partial already captured by each QSA projection."""
    counters = defaultdict(float)

    def timed(call, key):
        def measure(*args, **kwargs):
            start = perf_counter_ns()
            value = call(*args, **kwargs)
            counters[key] += elapsed(start)
            return value
        return measure

    def collect(call):
        def wrapped(*args, **kwargs):
            value = call(*args, **kwargs)
            counters["expert_compute_ms"] += value[1]["compute_ms"]
            return value
        return wrapped

    with ExitStack() as stack:
        for obj, attr, key in ((model, "_embed", "embed_ms"), (model.ple, "forward", "ple_ms")):
            stack.enter_context(patch.object(obj, attr, timed(getattr(obj, attr), key)))
        for layer in model.qsa.values():
            stack.enter_context(patch.object(layer, "forward", timed(layer.forward, "qsa_wall_ms")))
            for attr in ("proj_q", "proj_o"):
                project = getattr(layer, attr)
                linear, = project.args
                if linear.func != model.bank.linear:
                    raise ValueError("Unexpected QSA projection binding")
                wrapped = partial(project.func, timed(linear, "linear_wall_ms"), **project.keywords)
                stack.enter_context(patch.object(layer, attr, wrapped))
        for attr in ("gdn_moe_layer", "qsa_post_moe_layer"):
            stack.enter_context(patch.object(model.bank, attr, collect(getattr(model.bank, attr))))
        yield counters


def ledger_step(index, wall, native, py):
    calls = {k: v for k, v in native.items() if k.endswith("_calls")}
    if calls != dict(gdn_calls=30, qsa_calls=10, hc_calls=10, linear_calls=20, head_calls=1):
        raise ValueError(f"Incomplete decode step {index}: {calls}")
    parts = {k: v for k, v in native.items() if k.endswith("_ms")}
    parts.update(embed_ms=py["embed_ms"], ple_ms=py["ple_ms"],
                 qsa_torch_ms=py["qsa_wall_ms"] - py["linear_wall_ms"])
    parts["python_and_other_ms"] = wall - sum(parts.values())
    if not all(math.isfinite(v) and v >= 0 for v in parts.values()) or wall <= 0:
        raise ValueError(f"Invalid or overlapping step {index}: {parts}")

    def layers(*keys):
        return sum(parts[f"{layer}_{key}_ms"] for layer in ("gdn", "qsa") for key in keys)

    cpu = layers("cpu_expert")
    signals = dict(
        moe_handoff_exposed_ms=layers("d2h", "g2_launch", "g2_join_wait", "h2d"),
        gdn_handoff_ms=parts["gdn_input_handoff_ms"] + parts["gdn_output_enqueue_ms"],
        gdn_g1_ms=parts["gdn_g1_ms"], cpu_expert_total_ms=cpu,
        cpu_compute_ms=py["expert_compute_ms"], route_ms=layers("route"),
        cpu_sched_prepare_ms=layers("route") + cpu - py["expert_compute_ms"],
        g2_join_wait_ms=layers("g2_join_wait"),
        python_and_graph_boundary_ms=parts["python_and_other_ms"]
        + layers("input_handoff", "output_enqueue")
        + sum(parts[x + "_transfer_ms"] for x in ("hc", "linear", "head")),
        step_wall_ms=wall)
    return dict(step=index, step_wall_ms=wall, decode_step_ms=wall, calls=calls,
                parts_ms=parts, pct=shares(parts), signals=signals,
                qsa_forward_wall_ms=py["qsa_wall_ms"], linear_wall_ms=py["linear_wall_ms"])


def ledger_summary(steps):
    # The component medians do not generally add to the median step.
    # Report their actual values and normalize their composition separately.
    parts = {k: describe(s["parts_ms"][k] for s in steps) for k in steps[0]["parts_ms"]}
    signals = {k: describe(s["signals"][k] for s in steps) for k in steps[0]["signals"]}
    summary = dict(parts_ms=parts, signals=signals, decode_step_ms=signals["step_wall_ms"],
                   mean_pct=shares({k: v["mean"] for k, v in parts.items()}),
                   normalized_median_pct=shares({k: v["median"] for k, v in parts.items()}),
                   notes=["Only parts_ms is additive. Signals and wrapper walls overlap it.",
                          "CPU expert host interval overlaps asynchronous g2.",
                          "g2_join_wait_ms is exposed GPU wait after the CPU finishes.",
                          "Median shares use sum of component medians, mean shares use mean wall."])
    m = {k: v["median"] for k, v in signals.items()}
    flags = dict(trigger_S3_1=m["moe_handoff_exposed_ms"] >= 4,
                 trigger_S3_2=m["gdn_handoff_ms"] >= 2,
                 trigger_S3_3_cpu_sched=m["cpu_expert_total_ms"] >= 18
                 and m["cpu_sched_prepare_ms"] >= 3,
                 trigger_S3_3_4layer_fusion=m["python_and_graph_boundary_ms"] >= 4,
                 above_52ms_warning=m["step_wall_ms"] > 52)
    advice = dict(trigger_S3_1="优先推进 S3.1（MoE 异步交接与去主机等待）",
                  trigger_S3_2="推进 S3.2（GDN 持久原生布局）",
                  trigger_S3_3_cpu_sched="触发反悔：恢复 GGML CPU 线程池/粒度与输入量化复用（不手写 IQ3_S 内核）",
                  trigger_S3_3_4layer_fusion="触发反悔：试四层单元（GDN×3 + QSA）原生图边界合并（不做 40 层整图）",
                  above_52ms_warning="距离 20 tok/s (50 ms/step) 仍有明显差距，结合时间账本复核被暂缓方向")
    return summary, dict(**m, **flags, statistic="median of per-step signals",
                         gdn_handoff_and_g1_check="input + output is a proxy. Removable copies/transposes require measurement.",
                         cpu_sched_estimate="route + expert wall - Stats.compute_ms, excludes barriers inside compute",
                         actions=[advice[k] for k, active in flags.items() if active])


class Experiment:
    def __init__(self, args, model, tokenizer, prompts, refs):
        self.args, self.model, self.tokenizer = args, model, tokenizer
        self.prompts, self.refs = prompts, refs
        self.state = model.new_state()

    def request(self, case, phase, counters=None):
        from qwen4_q6 import q5, check
        model, args = self.model, self.args
        prompt = self.prompts[case]
        fixed = case == "513" or args.fixed_all
        check(len(prompt) + 64 <= args.max_len, f"Insufficient context for {case}")
        tokens, times, readings = [], [], []
        run = model._run
        prefill = first = None

        def forward(*a, **kw):
            nonlocal prefill, boundary
            boundary = perf_counter_ns()
            value = run(*a, **kw)
            if prefill is None:
                prefill = elapsed(start)
            return value

        def receive(token):
            nonlocal first
            # End after token selection, before decoding or reading the native counters.
            end = perf_counter_ns()
            if not tokens:
                first = (end - start) / 1e6
            else:
                times.append((end - boundary) / 1e6)
                if counters is not None:
                    readings.append((model.bank.read_handoff_profile(), dict(counters)))
            tokens.append(token)
            self.tokenizer.decode(tokens, skip_special_tokens=True).rstrip("\ufffd")
            if counters is not None:
                counters.clear()
                model.bank.reset_handoff_profile()

        with patch.object(model, "_run", forward):
            total = perf_counter_ns()
            self.state.reset()
            start = boundary = perf_counter_ns()
            result = model.generate(prompt, self.state, max_new_tokens=64, max_context=args.max_len,
                                    prefill_chunk=args.prefill_chunk, ignore_eos=fixed,
                                    stop_token_ids=self.tokenizer.eos_token_ids, on_token=receive)
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
            duration = elapsed(total)
        check(tokens and tokens == result["tokens"] and (not fixed or len(tokens) == 64),
              f"Unexpected token count for {case}")
        row = dict(case=case, phase=phase, fixed=fixed, prompt_tokens=len(prompt),
                   prefill_ms=prefill, first_token_ms=first, decode_step_ms=times,
                   decode_tok_s=1000 * len(times) / sum(times) if times else None,
                   total_ms=duration, tokens=tokens, token_count=len(tokens),
                   tokens_sha256=hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
                   stop_reason=result["stop_reason"], text=text, task_pass=True)
        if case in self.refs:
            # Fixed runs may continue beyond EOS. Evaluate the natural prefix only.
            prefix = next((i + 1 for i, t in enumerate(tokens)
                           if t in self.tokenizer.eos_token_ids), len(tokens))
            quality = dict(tokens=tokens[:prefix], stop_reason=result["stop_reason"],
                           text=self.tokenizer.decode(tokens[:prefix], skip_special_tokens=True))
            if tokens[prefix - 1] in self.tokenizer.eos_token_ids:
                quality["stop_reason"] = "eos"
            q5.evaluate(case, quality, self.refs[case])
            row.update(quality=quality, task_pass=quality["task_pass"])
        if counters is not None:
            check(len(readings) == len(times) == 63, "Incomplete 513+64 profile")
            row["ledger"] = [ledger_step(i, wall, *reading)
                             for i, (wall, reading) in enumerate(zip(times, readings), 1)]
        return row

    def series(self, case, cold=True):
        result = {}
        if cold:
            result["cold"] = self.request(case, "cold")
            result["cold_summary"] = summarize([result["cold"]])
        for phase in ("warmup", "hot"):
            count = self.args.warmup if phase == "warmup" else self.args.repeats
            result[phase] = [self.request(case, phase) for _ in range(count)]
        result["summary"] = summarize(result["hot"])
        return result

    def profile(self, report):
        bank = self.model.bank
        if not bank.has_handoff_profile:
            raise ValueError("Missing Q6 handoff ABI")
        blocks = report["abba"] = []
        report["timing_scope"] = dict(
            abba="Native handoff probes only. Both arms use the same step timer.",
            decode_step_ms="From _run entry to on_token entry, including token selection.",
            ledger="Python layer hooks are inside the step. Tokenizer, counter reads and resets "
                   "are included only in total_ms.")
        try:
            for enabled in (False, True, True, False):
                bank.set_handoff_profile(enabled)
                blocks.append(dict(enabled=enabled, **self.series("513", cold=False)))
            off, on = (median(t for b in blocks if b["enabled"] == flag
                              for row in b["hot"] for t in row["decode_step_ms"])
                       for flag in (False, True))
            overhead = (on - off) / off * 100
            within = overhead <= 3.0 or math.isclose(overhead, 3.0, rel_tol=0, abs_tol=1e-12)
            report["perturbation"] = dict(off_median_ms=off, on_median_ms=on,
                                          overhead_pct=overhead, within_3pct=within)
            bank.set_handoff_profile(True)
            with probes(self.model) as counters:
                row = self.request("513", "ledger", counters)
        finally:
            bank.set_handoff_profile(False)
        report["profile"] = row
        report["ledger_summary"], report["recommendations"] = ledger_summary(row["ledger"])
        report["tokens_equal"] = all(r["tokens"] == row["tokens"] for b in blocks for r in b["hot"])


def engine(args, report):
    import qwen4_q6 as q6
    profile = args.mode == "handoff-profile"
    binary = args.binary or (PROFILE if profile else STABLE)
    path, digest = cli.verify_bridge_binary(args.dll_dir, binary,
                                            allow_unverified=args.allow_unverified_binary)
    if not profile and not args.allow_unverified_binary and digest != cli.BRIDGE_SHA256[STABLE]:
        raise ValueError(f"Expected locked Q6 bridge, got {digest}")
    if profile and (path.name.lower() in cli.BRIDGE_SHA256 or digest in cli.BRIDGE_SHA256.values()):
        raise ValueError("Use a separate profiling DLL")
    settings = q6.config(threads=args.threads, chunk=args.prefill_chunk)
    settings.update(binary=binary, max_len=args.max_len, dll_dir=args.dll_dir,
                    allow_unverified_binary=args.allow_unverified_binary)
    opts = argparse.Namespace(**settings)
    report.update(config=settings, dll_path=path, dll_sha256=digest,
                  gpu=q6.torch.cuda.get_device_name(0),
                  inputs_sha256=q6.q5.INPUTS_SHA)
    spec, tokenizer = cli.load_metadata(args.config_dir)
    prompts, refs = q6.q5.frozen_cases(args.runs, tokenizer)
    prompts["513"] = q6.q5.build_length_prompt(tokenizer, 513)
    q6.torch.set_num_threads(1)
    q6.torch.manual_seed(43)
    q6.torch.cuda.set_device(0)
    backends = []
    with q6.WeightStore(args.model, rehash=args.rehash) as store:
        report["initial"] = q6.release(store, backends)
        q6.verify_release(report["initial"])
        try:
            with ExitStack() as stack:
                started = perf_counter_ns()
                model, cpu, gpu = cli.load_model(stack, store, spec, opts, max_len=args.max_len,
                                                 threads=args.threads)
                backends.extend((cpu, gpu))
                q6.check(opts.dll_sha256 == digest, "Bridge changed during load")
                q6.check(store.leases == 40, "Expected 40 expert leases")
                bench = Experiment(args, model, tokenizer, prompts, refs)
                report["load_ms"] = elapsed(started)
                if profile:
                    bench.profile(report)
                else:
                    cases = report["cases"] = {}
                    for case in args.cases:
                        cases[case] = bench.series(case)
                    report["quality_pass"] = all(
                        r["task_pass"] for c in cases.values()
                        for r in (c["cold"], *c["warmup"], *c["hot"]))
        except Exception as exc:
            clear_frames(exc.__traceback__)
            raise
        finally:
            bench = model = None
            report["released"] = q6.release(store, backends)
            q6.verify_release(report["released"])


def require_idle(binary):
    # No CUDA initialization in the controller. tasklist /M works without CIM.
    torch = sys.modules.get("torch")
    if torch and torch.cuda.is_initialized():
        raise RuntimeError("Controller already has a CUDA context")
    if os.name == "nt":
        for pattern in dict.fromkeys((*cli.BRIDGE_SHA256, "q2_bridge.dll", PROFILE, binary)):
            if not pattern:
                continue
            output = subprocess.check_output(["tasklist", "/M", pattern, "/FO", "CSV", "/NH"],
                                             timeout=30)
            if re.search(rb'(?m)^"[^"]+","\d+",', output):
                raise RuntimeError(f"Engine DLL already loaded: {output[:500]!r}")


def child(args, name, mode="baseline"):
    require_idle(args.binary)
    out = args.out / name
    debug = name == "debug_probe"
    env = os.environ.copy()
    env.pop(DISABLE, None)
    env.pop(DEBUG, None)
    if name == "disabled":
        env[DISABLE] = "1"
    if debug:
        env[DEBUG] = "1"
    command = [sys.executable, str(Path(__file__).resolve()), "--mode", mode, "--out", str(out),
               "--cases", "513" if debug else ",".join(args.cases),
               "--repeats", "1" if debug else str(args.repeats),
               "--warmup", "0" if debug else str(args.warmup)]
    for key in ("threads", "prefill_chunk", "max_len", "dll_dir", "model", "config_dir", "runs"):
        command.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
    if args.binary and mode != "handoff-profile":
        command.extend(["--binary", args.binary])
    for key in ("fixed_all", "allow_unverified_binary", "rehash"):
        if getattr(args, key):
            command.append("--" + key.replace("_", "-"))
    log = args.out / ("graph_debug_stderr.log" if debug else name + "_stderr.log")
    with log.open("xb") as stderr:
        result = subprocess.run(command, env=env, stderr=stderr)
    if result.returncode:
        raise RuntimeError(f"{name} exit={result.returncode}, see {log}")
    return json.loads((out / "report.json").read_bytes())


def compare(a, b):
    result = {}
    for key in ("median", "mean"):
        x, y = (case["summary"]["decode_step_ms"][key] for case in (a, b))
        delta = y - x if x and y is not None else None
        result[key] = dict(default_ms=x, disabled_ms=y, delta_ms=delta,
                           change_pct=delta / x * 100 if delta is not None else None)
    for phase in ("cold", "warmup", "hot"):
        left, right = ([c[phase]] if phase == "cold" else c[phase] for c in (a, b))
        result[phase + "_tokens_equal"] = [x["tokens"] == y["tokens"]
                                          for x, y in zip(left, right, strict=True)]
    result["tokens_equal"] = all(all(result[k + "_tokens_equal"]) for k in ("cold", "warmup", "hot"))
    return result


def graph_ab(args, report):
    runs = report["runs"] = {}
    for name in ("default", "disabled", "debug_probe"):
        runs[name] = child(args, name)
    a, b = runs["default"], runs["disabled"]
    report.update(dll_path=a["dll_path"], dll_sha256=a["dll_sha256"])
    if len({r["dll_sha256"] for r in runs.values()}) != 1:
        raise ValueError("Graph comparison used different binaries")
    report["quality_pass"] = a["quality_pass"] and b["quality_pass"]
    report["comparison"] = {k: compare(a["cases"][k], b["cases"][k]) for k in args.cases}
    pattern = re.compile("graph|capture|warmup|instantiate", re.I)
    log = args.out / "graph_debug_stderr.log"
    excerpt = {}
    count = 0
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if pattern.search(line):
                count += 1
                if len(excerpt) < 100:
                    excerpt[line.strip()] = None
    report.update(graph_debug_stderr=log, graph_debug_matching_lines=count,
                  graph_debug_excerpt=list(excerpt))


def main(args):
    from qwen4_q6 import command, q5
    args.cases = [x.strip() for x in args.cases.split(",")]
    if len(set(args.cases)) != len(args.cases) or set(args.cases) - {"513", "zh", "code"}:
        raise ValueError("Expected unique cases from 513,zh,code")
    if args.repeats < 1 or args.warmup < 0 or not 1 <= args.threads <= 64:
        raise ValueError("Expected repeats >= 1, warmup >= 0 and 1..64 threads")
    if not 1 <= args.prefill_chunk <= 256 or not 1 <= args.max_len <= cli.Q7_MAX_LEN:
        raise ValueError("Invalid prefill chunk or context length")
    if args.binary is not None:
        cli.validate_binary(args.binary)
    if ("513" in args.cases or args.mode != "baseline") and args.max_len < 577:
        raise ValueError("513+64 requires --max-len >= 577")
    root = args.runs.resolve().parent if args.runs else q5.deployment()
    args.runs = args.runs or root / "runs"
    cli.resolve_paths(args, root)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(mode=args.mode, status="FAIL", clock="perf_counter_ns", args=vars(args),
                  pid=os.getpid(), graph_env={k: os.getenv(k) for k in (DISABLE, DEBUG)},
                  gpu_initial=gpu_info())
    try:
        report.update(commit=command("git", "rev-parse", "HEAD"),
                      dirty=bool(command("git", "status", "--porcelain")))
        if args.mode == "all":
            for mode in ("baseline", "graph-ab", "handoff-profile"):
                report[mode] = child(args, mode, mode)
            report["recommendations"] = report["handoff-profile"]["recommendations"]
            report["quality_pass"] = all(report[k]["quality_pass"] for k in ("baseline", "graph-ab"))
        elif args.mode == "graph-ab":
            graph_ab(args, report)
        else:
            engine(args, report)
        report["status"] = "PASS" if report.get("quality_pass", True) else "QUALITY_FAILED"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["gpu_final"] = gpu_info()
        with (args.out / "report.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, default=str, allow_nan=False)


if __name__ == "__main__":
    main(build_parser().parse_args())
