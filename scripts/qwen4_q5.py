"""Windows Q5 full-model acceptance and single-slot latency measurements."""
import argparse
import ast
from concurrent.futures import CancelledError
from contextlib import ExitStack
import ctypes as C
import gc
import json
import operator
from pathlib import Path
import re
import sys
from threading import Event
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_cli as cli
from qwen4_q4 import INPUTS_SHA, check, deployment, digest, error, load_trace, memory
from nanovllm.weights.manifest import LOCK, REV, WeightStore

DLL_HASHES = {
    "q5_bridge.dll": "6736f12fa6b66d730bb40043b54ecb24e65f338ba6b972a32dad2de891f3768d",
    "q3_bridge.dll": "9e9e7183b370afdc1592932212a5cd074c40c6322d19b788a3960772a852ca68",
}
CASES = ("zh", "code", "math", "json", "block", "long")
TRACE_LIMIT = 0.25
MIN_COSINE = 0.98
ANSWERS = {"math": "323", "block": "LUNA-27", "long": "\u96ea\u677e"}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_paths(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path)
    return parser


def guardrails():
    parser = cli.build_parser()
    rejected = []
    for option in ("--enable-mtp", "--image", "--video", "--cache-mib 64",
                   "--expert-policy gpu-cache", "--max-len 2048"):
        args = parser.parse_args(["--prompt", "test", *option.split()])
        try:
            cli.validate_args(args)
        except ValueError:
            rejected.append(option)
        else:
            raise ValueError(f"CLI accepted {option}")
    return rejected


def frozen_cases(runs, tokenizer):
    raw = (runs / "q1/inputs/inputs.json").read_bytes()
    check(digest(raw) == INPUTS_SHA, "Frozen inputs.json")
    inputs = json.loads(raw)
    check(tuple(inputs["eos_ids"]) == tokenizer.eos_token_ids, "EOS IDs")
    frozen = {}
    for case in inputs["cases"]:
        name = case["name"]
        rendered = tokenizer.render_chat(case["messages"][0]["content"],
                                         enable_thinking=inputs["enable_thinking"])
        ids = tokenizer.encode(rendered)
        check(name not in frozen and rendered == case["rendered"] and ids == case["ids"]
              and tokenizer.decode(ids) == rendered, f"Frozen input {name}")
        cli.validate_ids(ids, 1024)
        frozen[name] = ids
    summary = json.loads((runs / "q1/windows/summary.json").read_bytes())
    trial = summary["trials"]["B"]
    check(summary["inputs"] == INPUTS_SHA and trial["mode"] == "B"
          and trial["moe_cache_bytes"] == 0, "Static B reference")
    refs = {}
    for row in trial["outputs"]:
        name = row["case"]
        tokens = row["tokens"]
        check(0 < len(tokens) <= 64 and tokenizer.decode(tokens, skip_special_tokens=True)
              == row["text"], f"Reference decode {name}")
        check(tokens == refs.setdefault(name, row)["tokens"], f"Repeated output {name}")
    check(frozen.keys() == refs.keys() == set(CASES), "Incomplete frozen cases")
    return frozen, refs


def preflight(args, store):
    cli.validate_binary(args.binary)
    hashes = {name: digest((args.dll_dir / name).read_bytes()) for name in DLL_HASHES}
    check(hashes == DLL_HASHES, "Q3/Q5 bridge SHA-256")
    check(digest((args.dll_dir / args.binary).read_bytes()) == hashes["q5_bridge.dll"],
          "Selected binary must match q5_bridge.dll")
    lock = json.loads((args.runs / "q3/verification.json").read_bytes())
    check(lock["accepted"] == lock["control"] == hashes["q3_bridge.dll"]
          and lock["rev"] == REV and lock["sha256"] == [item[-1] for item in LOCK],
          "Q3 verification lock")
    check(len(store.maps) == 2 and len(store.tensors) == lock["tensors"] == 912, "GGUF pair")
    store.ple_config()
    spec, tokenizer = cli.load_metadata(args.config_dir)
    check(spec.layers == ("GDN", "GDN", "GDN", "QSA") * 10 and spec.ple_indices == (1,),
          "Qwen4 topology")
    frozen, refs = frozen_cases(args.runs, tokenizer)
    traces = {}
    for name, path, length, expected in (
            ("block", "q3/reference/trace", 128, lock["reference"]["hashes"]),
            ("zh", "q1/audit/trace", 33, None)):
        folder = args.runs / path
        ids, token, nodes, _ = load_trace(folder, frozen, expected)
        steps = json.loads((folder / "results.jsonl").read_bytes())["steps"][:2]
        check(ids == frozen[name][:length] and len(ids) == length and len(steps) == 2
              and all(len(step["top10"]) == 10 for step in steps), f"Trace {name}")
        traces[name] = (ids, token, nodes, steps)
    verified = dict(status="PASS", dll_sha256=hashes, binary=args.binary, revision=REV,
                    headers=2, tensors=912, rehash=args.rehash, layers=40, gdn=30, qsa=10,
                    ple_indices=spec.ple_indices, input_sha256=INPUTS_SHA, frozen_cases=len(frozen),
                    rejected=guardrails())
    return verified, spec, tokenizer, frozen, refs, traces


def build_length_prompt(tokenizer, size):
    """Pad only the user turn with one ordinary token per apple."""
    if type(size) is not int or not 1 <= size < 1024:
        raise ValueError("Expected a prompt length in 1..1023")
    question = "How many apples?"
    base = tokenizer.render_chat(question, enable_thinking=False)
    count = size - len(tokenizer.encode(base))
    check(count > 0, "Prompt too short for the chat template and user body")
    body = question + " apple" * count
    rendered = tokenizer.render_chat(body, enable_thinking=False)
    ids = tokenizer.encode(rendered)
    cli.validate_ids(ids, 1024)
    check(len(ids) == size and tokenizer.decode(ids) == rendered, "Unexpected chat tokenization")
    return ids


def snapshot():
    # PROCESS_MEMORY_COUNTERS starts with two DWORDs followed by eight SIZE_Ts.
    class Counters(C.Structure):
        _fields_ = [("size", C.c_uint32), ("faults", C.c_uint32),
                    ("peak", C.c_size_t), ("current", C.c_size_t), ("rest", C.c_size_t * 6)]

    counters = Counters()
    counters.size = C.sizeof(counters)
    kernel = C.windll.kernel32
    kernel.GetCurrentProcess.restype = C.c_void_p
    handle = C.c_void_p(kernel.GetCurrentProcess())
    check(C.windll.psapi.GetProcessMemoryInfo(handle, C.byref(counters), counters.size),
          "GetProcessMemoryInfo")
    return dict(memory(), working_set=counters.current, process_peak_working_set=counters.peak)


def compare_logits(scores, expected):
    values, indices = scores.topk(10)
    actual = list(zip(indices.tolist(), values.tolist()))
    ref_ids, ref_scores = zip(*expected)
    aligned = scores[list(ref_ids)].cpu()
    return dict(actual=actual, reference=expected, top1_match=actual[0][0] == ref_ids[0],
                overlap=len(set(indices.tolist()).intersection(ref_ids)),
                same_order=indices.tolist() == list(ref_ids),
                reference_id_logits=aligned.tolist(), error=error(aligned, torch.tensor(ref_scores)))


def align(model, state, traces, failures):
    results = {}
    for name, (ids, token, nodes, steps) in traces.items():
        state.reset()
        results[name] = []
        for step, chunk in enumerate((ids, [token])):
            logits, actual = model.forward_chunk(chunk, state, record_nodes=True)
            check(torch.isfinite(logits).all(), f"{name} step {step} non-finite logits")
            metrics = {}
            for key in ("l_last-39", "result_norm"):
                ref = nodes[step][key]
                value = actual[key][-1:]
                if key == "result_norm":
                    value = value.unsqueeze(1)
                metrics[key] = error(value, ref)
                if metrics[key]["rel"] > TRACE_LIMIT or metrics[key]["cosine"] < MIN_COSINE:
                    failures.append(f"{name} step {step} {key}")
            if name == "block":
                top = compare_logits(logits[0], steps[step]["top10"])
                metrics["top10"] = top
                if not top["top1_match"]:
                    failures.append(f"{name} step {step} logits")
            results[name].append(metrics)
    return results


def first_diff(tokens, ref):
    for i, (actual, expected) in enumerate(zip(tokens, ref)):
        if actual != expected:
            return i
    return None if len(tokens) == len(ref) else min(len(tokens), len(ref))


def replay(model, state, ids, ref, index):
    prefix = ref[:min(len(ref), index + 4)]
    state.reset()
    result = model.generate(ids, state, max_new_tokens=64, max_context=1024, prefill_chunk=128,
                            forced_tokens=prefix, ignore_eos=True)
    check(result["tokens"] == prefix, "Incomplete forced replay")
    diagnostic = dict(forced_tokens=prefix, trace=result["forced_trace"])
    if index < len(prefix):
        step = result["forced_trace"][index]
        diagnostic.update(top5=step["top10"][:5], reference_token=step["token"],
                          reference_rank=step["rank"], reference_logit=step["logit"],
                          logit_gap=step["gap"])
    return diagnostic


def square_value(node, variables):
    """Evaluate bounded integer arithmetic without executing generated Python."""
    if isinstance(node, ast.Name) and node.id in variables:
        return variables[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp):
        left = square_value(node.left, variables)
        right = square_value(node.right, variables)
        if isinstance(node.op, ast.Pow) and 0 <= right <= 8 and left.bit_length() <= 256:
            return left ** right
        operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
        if type(node.op) in operations:
            return operations[type(node.op)](left, right)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "pow"
            and len(node.args) == 2 and not node.keywords):
        base, exponent = (square_value(arg, variables) for arg in node.args)
        if 0 <= exponent <= 8 and base.bit_length() <= 256:
            return base ** exponent
    raise ValueError("Unsupported square expression")


def check_square(source):
    try:
        tree = ast.parse(source)
        compile(tree, "<square>", "exec")
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            return False
        fn = tree.body[0]
        args = fn.args
        params = args.posonlyargs + args.args
        if (fn.name != "square" or fn.decorator_list or len(params) != 1 or args.defaults
                or args.vararg or args.kwarg or args.kwonlyargs):
            return False
        body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
        if not body or not isinstance(body[-1], ast.Return):
            return False
        variables = {params[0].arg: 5}
        for statement in body[:-1]:
            if (not isinstance(statement, ast.Assign) or len(statement.targets) != 1
                    or not isinstance(statement.targets[0], ast.Name)):
                return False
            variables[statement.targets[0].id] = square_value(statement.value, variables)
        return square_value(body[-1].value, variables) == 25
    except (SyntaxError, ValueError, RecursionError):
        return False


def check_structured(name, text):
    if "```" in text:
        match = re.search(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
        if not match:
            return False
        text = match.group(1)
    if name == "code":
        return check_square(text.strip())
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return False
    return value == {"name": "moon", "count": 3} and type(value["count"]) is int


def evaluate(name, result, ref):
    text = result["text"]
    result.update(first_diff=first_diff(result["tokens"], ref["tokens"]),
                  text_match=text == ref["text"], reference_tokens=ref["tokens"],
                  reference_text=ref["text"], fenced="```" in text)
    if name == "zh":
        valid = (result["stop_reason"] == "eos" and "\ufffd" not in text
                 and bool(re.search(r"[\u4e00-\u9fff]", text)))
    elif name in ANSWERS:
        valid = text == ANSWERS[name]
    else:
        valid = result["stop_reason"] == "eos" and check_structured(name, text)
    result["task_pass"] = valid


def unchanged(state, before):
    if state.seq_len != before.seq_len:
        return False
    for group in ("gdn", "ple", "qsa"):
        for i, layer in getattr(state, group).items():
            original = getattr(before, group)[i]
            for key, value in vars(layer).items():
                old = getattr(original, key)
                if isinstance(value, torch.Tensor):
                    if not torch.equal(value, old):
                        return False
                elif value != old:
                    return False
    return True


def recovery(model, state, tokenizer, frozen, failures):
    def math():
        return cli.run_request(model, tokenizer, state, frozen["math"])

    first = math()
    block = cli.run_request(model, tokenizer, state, frozen["block"])
    second = math()
    same = first["tokens"] == second["tokens"]
    if not same or first["text"] != "323" or block["text"] != "LUNA-27":
        failures.append("math -> block -> math")
    report = dict(sequence=[first, block, second], math_match=same)
    for exc in (CancelledError, RuntimeError):
        cancel = Event()
        state.reset()
        prefix = frozen["math"][:8]
        model.prefill(prefix, state)
        check(state.seq_len == 8, "Expected an active eight-token prefix")
        before = state.clone()
        emitted = []

        def interrupt(token):
            emitted.append(token)
            if len(emitted) == 2:
                if exc is CancelledError:
                    cancel.set()
                else:
                    raise RuntimeError("Injected Q5 failure")

        try:
            model.generate(frozen["math"][8:], state, cancel=cancel, on_token=interrupt)
        except exc as caught:
            if exc is RuntimeError and str(caught) != "Injected Q5 failure":
                raise
        else:
            raise ValueError(f"Missing {exc.__name__}")
        clean = state.seq_len == 8 and unchanged(state, before)
        del before
        restored = math()
        report[exc.__name__] = dict(prefix_tokens=len(prefix), emitted=emitted, clean=clean,
                                    recovered=restored)
        if (not clean or len(emitted) != 2 or restored["text"] != "323"
                or restored["tokens"] != first["tokens"]):
            failures.append(exc.__name__)
    return report


def experiment(model, tokenizer, frozen, refs, traces, cpu, gpu, report):
    state = model.new_state()
    failures = report["failures"]
    smoke = cli.run_request(model, tokenizer, state, [248045], max_new_tokens=2, ignore_eos=True)
    check(len(smoke["tokens"]) == 2 and state.seq_len == 2, "One-token smoke test")
    report["smoke"] = smoke
    report["trace"] = align(model, state, traces, failures)
    report["cases"] = {}
    for name in CASES:
        result = cli.run_request(model, tokenizer, state, frozen[name])
        evaluate(name, result, refs[name])
        if result["first_diff"] is not None:
            result["replay"] = replay(model, state, frozen[name], refs[name]["tokens"], result["first_diff"])
        if not result["task_pass"]:
            failures.append(name)
        report["cases"][name] = result
        print(name, result["stop_reason"], result["first_diff"], flush=True)

    report["lengths"] = {}
    for size in (32, 128, 513, 960):
        ids = build_length_prompt(tokenizer, size)
        torch.cuda.reset_peak_memory_stats()
        result = cli.run_request(model, tokenizer, state, ids)
        result["memory"] = dict(snapshot(), torch_peak_live=torch.cuda.max_memory_allocated(),
                                torch_peak_reserved=torch.cuda.max_memory_reserved(),
                                cpu_arena=cpu.info(), gpu_arena=gpu.info())
        report["lengths"][size] = result
        print(size, result["prefill_ms"], result["decode_tok_s"], flush=True)
    report["recovery"] = recovery(model, state, tokenizer, frozen, failures)


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    root = args.runs.resolve().parent if args.runs else deployment()
    args.runs = args.runs or root / "runs"
    cli.resolve_paths(args, root)
    report = dict(status="FAIL", failures=[], trace_rel_limit=TRACE_LIMIT,
                  trace_min_cosine=MIN_COSINE, torch=str(torch.__version__))
    try:
        with ExitStack() as stack:
            store = stack.enter_context(WeightStore(args.model, rehash=args.rehash))
            verified, spec, tokenizer, frozen, refs, traces = preflight(args, store)
            report["preflight"] = verified
            torch.set_num_threads(1)
            torch.manual_seed(43)
            torch.cuda.set_device(0)
            report["initial"] = snapshot()
            torch.randn(128, 2048, device="cuda") @ torch.randn(2048, 256, device="cuda")
            torch.cuda.synchronize()
            report["primed"] = snapshot()
            started = perf_counter()
            model, cpu, gpu = cli.load_model(stack, store, spec, args)
            report["load_s"] = perf_counter() - started
            report["resident"] = dict(snapshot(), leases=store.leases, cpu_arena=cpu.info(),
                                      gpu_arena=gpu.info())
            check(store.leases == 40, "Expected 40 expert leases")
            experiment(model, tokenizer, frozen, refs, traces, cpu, gpu, report)
            report["arena"] = dict(cpu=cpu.info(), gpu=gpu.info())
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        released = dict(snapshot(), leases=store.leases, cpu_arena=bool(cpu.arena),
                        gpu_arena=bool(gpu.arena), cpu_children=len(cpu.children),
                        gpu_children=len(gpu.children))
        report["released"] = released
        check(not store.leases and not cpu.children and not gpu.children and not cpu.arena
              and not gpu.arena and released["torch_live"] == report["primed"]["torch_live"],
              "Unreleased resources")
        check(not report["failures"], report["failures"])
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        with (args.out / "summary.json").open("x", encoding="utf-8") as log:
            json.dump(report, log, indent=2, ensure_ascii=False, allow_nan=False)
    print("PASS", flush=True)


if __name__ == "__main__":
    main(build_parser().parse_args())
