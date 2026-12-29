"""Q7 static-B long-context checks and single-slot measurements on Windows."""
import argparse
from concurrent.futures import CancelledError
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from threading import Event
from time import perf_counter
from traceback import clear_frames
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_q6 as q6
from qwen4_q6 import cli, check, snapshot, WeightStore


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_paths(parser, binary="q6_bridge.dll")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-len", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--duration-s", type=float, default=300)
    parser.add_argument("--stage", choices=("boundary", "needle", "perf", "stability", "reuse", "all"),
                        default="all")
    parser.add_argument("--quick", action="store_true")
    return parser


def prompt(tok, size, seed=17, depth=.5, kind="key", crossing=None):
    """Place a complete record at a known token offset inside the rendered user turn."""
    rng = random.Random(seed)
    key = f"K{rng.randrange(100000, 999999)}"
    value = f"V{rng.randrange(100000, 999999)}"
    if kind == "copy":
        value += ", amber!\nBlue: 7?"
        record = f"\nBEGIN {key}\n{value}\nEND {key}\n"
        query = (f"\nCopy the passage between BEGIN {key} and END {key} verbatim. "
                 "Preserve punctuation and line breaks. Output only the passage."
                 " Do not include the BEGIN or END lines.")
    else:
        record = f"\nAccess code for {key}: {value}\n"
        query = f"\nWhat is the access code for {key}? Output only the code."
    if kind == "missing":
        key = "ABSENT-77"
        value = "NOT_FOUND"
        query = f"\nWhat is the access code for {key}? If missing, output only NOT_FOUND."
    system = "Return only the requested answer, without explanation, quotes or formatting."
    left, right = tok.render_chat("{BODY}", system=system, enable_thinking=False).split("{BODY}")
    head, tail = tok.encode(left), tok.encode(query + right)
    target = tok.encode(record)
    available = size - len(head) - len(tail) - len(target)
    offset = crossing - len(target) // 2 if crossing else round(size * depth)
    before = offset - len(head)
    check(0 <= before <= available, "Insufficient room for needle")
    lines = []
    for i in range(1, size // 5 + 2):
        lines.append(f"{i}. The {rng.choice(('road', 'hill', 'field', 'lake'))} is quiet.\n")
    filler = tok.encode("".join(lines))
    # Truncate neutral padding only. Keep the delimiters and template intact.
    ids = head + filler[:before] + target + filler[before:available] + tail
    check(len(ids) == size and (not crossing or offset < crossing < offset + len(target)),
          "Invalid prompt geometry")
    cli.validate_ids(ids, size + 1)
    return dict(ids=ids, seed=seed, offset=offset, depth=offset / size, kind=kind,
                crossing=crossing, expected=value, key=key)


def needle_cases(tok, capacity, quick):
    size = capacity - 128
    for seed in ((17,) if quick else (17, 83)):
        for depth in (.05, .5, .95):
            for kind in ("key", "copy"):
                yield prompt(tok, size, seed, depth, kind)
    if not quick:
        for boundary in (128, 2048):
            yield prompt(tok, size, boundary, crossing=boundary)
        for seed in (19, 91):
            yield prompt(tok, size, seed, kind="missing")


def references(args, tok, report):
    exe = args.dll_dir / "q7_ref.exe"
    report["ref_sha256"] = hashlib.sha256(exe.read_bytes()).hexdigest()
    model, = args.model.glob("*-00001-of-*.gguf")
    cases = report["reference"] = []
    for size in (2052, 4096):
        case = prompt(tok, size, size)
        path = args.out / f"ids-{size}.txt"
        path.write_text(" ".join(map(str, case["ids"])), encoding="ascii")
        dest = args.out / f"ref-{size}"
        argv = [exe, model, path, dest, *map(str, (args.max_len, 32, args.threads,
                                                *tok.eos_token_ids))]
        with (args.out / f"ref-{size}.log").open("xb") as log:
            subprocess.run(argv, cwd=args.dll_dir, stdout=log, stderr=log, check=True)
        meta = json.loads((dest / "meta.json").read_bytes())
        ref = json.loads((dest / "results.jsonl").read_bytes())
        check(meta["mode"] == "B" and meta["layers_cpu"] == 40 and
              meta["n_ctx"] == args.max_len and ref["prompt_len"] == size, "Reference mismatch")
        case.update(tokens=ref["tokens"], text=tok.decode(ref["tokens"], skip_special_tokens=True),
                    stop=ref["stop"], top10=ref["steps"][0]["top10"])
        cases.append(case)


def fingerprint(state):
    """Hash all tensors, including inactive rows, without a second CUDA slot."""
    h = hashlib.sha256(str(state.seq_len).encode())
    for group in (state.gdn, state.ple, state.qsa):
        for layer in group.values():
            for x in vars(layer).values():
                if isinstance(x, torch.Tensor):
                    h.update(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                else:
                    h.update(repr(x).encode())
    return h.hexdigest()


def rollback(model, state, ids, chunk):
    state.reset()
    # Establish a zero inactive suffix after slot reuse for the full-storage comparison.
    for s in state.qsa.values():
        s.k_cache.zero_()
        s.v_cache.zero_()
        s.indexer_k_pooled.zero_()
    model.prefill(ids[:4095], state, prefill_chunk=chunk)
    before = fingerprint(state)
    for error in (CancelledError, RuntimeError):
        event = Event()
        seen = []

        def interrupt(token):
            seen.append(token)
            if len(seen) == 2:
                if error is CancelledError:
                    event.set()
                else:
                    raise RuntimeError("Q7 callback")

        try:
            model.generate(ids[4095:4100], state, max_new_tokens=4, prefill_chunk=chunk,
                           ignore_eos=True, cancel=event, on_token=interrupt)
        except error as exc:
            check(len(seen) == 2 and (event.is_set() or str(exc) == "Q7 callback")
                  and fingerprint(state) == before, f"Rollback failed for {error.__name__}")
        else:
            raise AssertionError(f"Missing {error.__name__}")
    return dict(prefix=state.seq_len, cancelled=True, callback=True)


class Trial:
    def __init__(self, model, state, tok, opts, group):
        self.model, self.state, self.tok = model, state, tok
        self.opts, self.group = opts, group
        self.capacity, self.chunk = opts.max_len, opts.prefill_chunk

    def request(self, name, ids, *, limit=64, fixed=False, expected=None, phase=None, session=None):
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        options = {} if session is None else {"session": session}
        row = cli.run_request(self.model, self.tok, self.state, ids, max_new_tokens=limit,
                              max_context=self.capacity, prefill_chunk=self.chunk, ignore_eos=fixed,
                              **options)
        ok = (len(row["tokens"]) == limit and row["stop_reason"] == "max_new_tokens"
              if fixed else row["text"] == expected and row["stop_reason"] == "eos")
        row.update(case=name, phase=phase, expected=expected, task_pass=ok,
                   total_ms=(perf_counter() - start) * 1000, ttft_ms=row["first_token_ms"],
                   prefill_tok_s=row.get("prefilled_tokens", len(ids)) * 1000 / row["prefill_ms"],
                   torch_peak_live=torch.cuda.max_memory_allocated(), memory=snapshot())
        self.group["requests"].append(row)
        return row

    def compare(self, case):
        self.state.reset()
        logits = self.model.prefill(case["ids"], self.state, prefill_chunk=self.chunk)
        values, indices = logits[0].topk(10)
        top = list(zip(indices.tolist(), values.tolist()))
        tokens = []
        for step in range(32):
            if step:
                logits = self.model.forward_chunk([tokens[-1]], self.state)
            tokens.append(logits[0].argmax().item())
            if tokens[-1] in self.tok.eos_token_ids:
                break
        ref = dict(case["top10"])
        text = self.tok.decode(tokens, skip_special_tokens=True)
        overlap = [i for i, _ in top if i in ref]
        same = tokens == case["tokens"]
        self.group["requests"].append(dict(
            case=f"ref-{len(case['ids'])}", tokens=tokens, text=text, top10=top,
            top1_match=top[0][0] == case["top10"][0][0], top10_overlap=len(overlap),
            score_delta={i: v - ref[i] for i, v in top if i in ref}, tokens_match=same,
            task_pass=same and case["stop"] == "eos" and text == case["expected"]))

    def boundary(self, refs):
        for case in refs:
            self.compare(case)
        cap = self.capacity
        ids = prompt(self.tok, cap)["ids"]
        short = self.tok.encode(self.tok.render_chat("Compute 17 * 19. Output only the number."))
        first = self.request("A", short, expected="323")
        for space, count, stop in ((64, 64, "max_new_tokens"), (63, 64, "max_context"),
                                   (1, 1, "max_new_tokens")):
            self.state.reset()
            inputs = prompt(self.tok, cap - space)["ids"]
            row = self.model.generate(inputs, self.state, max_new_tokens=count,
                                      ignore_eos=space != 1, prefill_chunk=self.chunk)
            ok = len(row["tokens"]) == space and (row["stop_reason"] == stop or
                                                   (space == 1 and row["stop_reason"] == "eos"))
            row.update(case=f"C-{space}", task_pass=ok)
            self.group["requests"].append(row)
        second = self.request("A-repeat", short, expected="323")
        check(first["tokens"] == second["tokens"], "A/B/A contamination")
        self.state.reset()
        self.model.prefill(ids, self.state, prefill_chunk=self.chunk)
        check(self.state.seq_len == cap, "Short prefill")
        try:
            self.model.forward_chunk([1], self.state)
        except ValueError:
            self.group["overflow_rejected"] = True
        else:
            raise AssertionError("Accepted overflow")
        self.group["rollback"] = rollback(self.model, self.state, ids, self.chunk)

    def needle(self, quick):
        for i, case in enumerate(needle_cases(self.tok, self.capacity, quick)):
            row = self.request(f"needle-{i}", case["ids"], limit=128, expected=case["expected"])
            row.update(case)

    def perf(self, size, repeats):
        ids = prompt(self.tok, size)["ids"]
        cold = self.request(str(size), ids, fixed=True, phase="cold")
        warm = [self.request(str(size), ids, fixed=True, phase="warm") for _ in range(repeats)]
        self.group.update(cold=q6.summarize([cold]), warm=q6.summarize(warm),
                          peak_live=max(r["torch_peak_live"] for r in [cold, *warm]),
                          peak_working_set=max(r["memory"]["process_peak_working_set"]
                                               for r in [cold, *warm]))

    def reuse(self):
        size = self.capacity - 512
        first = prompt(self.tok, size, depth=.15)
        ids = first["ids"]
        offset = round(size * .85)
        key, value = "K825391", "V473612"
        record = self.tok.encode(f"\nAccess code for {key}: {value}\n")
        ids[offset:offset + len(record)] = record
        cli.validate_ids(ids, self.capacity)
        self.group.update(keys=[first["key"], key], offsets=[first["offset"], offset])

        session = self.model.new_session(self.state)
        one = self.request("turn-1", ids, expected=first["expected"], session=session)
        one["task_pass"] &= not one["prefix_reused"]
        query = f"What is the access code for {key}? Output only the code."
        full = cli.followup_ids(self.tok, ids, one["tokens"], query)
        cli.validate_ids(full, self.capacity)
        hot = self.request("turn-2-hot", full, expected=value, phase="hot", session=session)
        hot["task_pass"] &= (hot["prefix_reused"] and hot["reused_tokens"] > 0
                             and hot["prefilled_tokens"] < 128)
        # Without a session run_request resets this same slot before full prefill.
        cold = self.request("turn-2-cold", full, expected=value, phase="cold")
        tokens_match = hot["tokens"] == cold["tokens"]
        cold["task_pass"] &= tokens_match
        self.group.update(tokens_match=tokens_match,
                          hot_ttft_ms=hot["ttft_ms"], cold_ttft_ms=cold["ttft_ms"],
                          speedup=cold["ttft_ms"] / hot["ttft_ms"])

    def stability(self, duration):
        short = {name: self.tok.encode(self.tok.render_chat(question)) for name, question in (
            ("math", "Compute 17 * 19. Output only the number."),
            ("block", "The access code in this block is LUNA-27. Output only the access code."))}
        long = prompt(self.tok, self.capacity - 64)
        rows = self.group["requests"]
        samples = self.group["samples"] = []
        start = perf_counter()
        rounds = 0
        with q6.sampling(samples, start):
            while rounds < 2 or perf_counter() - start < duration:
                for name in ("math", "block", "long", "math", "block"):
                    if name == "long":
                        self.request(name, long["ids"], expected=long["expected"])
                    else:
                        self.request(name, short[name], expected=q6.q5.ANSWERS[name])
                rounds += 1
        drift = {}
        for name in ("math", "block", "long"):
            runs = [r for r in rows if r["case"] == name]
            drift[name] = {k: 100 * (runs[-1][k] / runs[0][k] - 1)
                           for k in q6.METRICS if runs[0][k] and runs[-1][k] is not None}
        self.group.update(rounds=rounds, duration_s=perf_counter() - start,
                          first_last_change_pct=drift, peak={k: max(s[k] for s in samples)
                          for k in ("temperature_c", "vram_used", "working_set")})


def session(args, report, spec, tok, store, stage, capacity, *params):
    settings = q6.config(threads=args.threads, chunk=args.prefill_chunk)
    settings.update(max_len=capacity, binary=args.binary)
    opts = SimpleNamespace(**settings, dll_dir=args.dll_dir)
    group = dict(stage=stage, config=settings, requests=[], status="FAIL")
    report["sessions"].append(group)
    print(stage, capacity, flush=True)
    backends = []
    group["initial"] = q6.release(store, backends)
    q6.verify_release(group["initial"])
    start = perf_counter()
    try:
        with ExitStack() as stack:
            model, cpu, gpu = cli.load_model(stack, store, spec, opts, max_len=capacity,
                                             threads=args.threads)
            backends.extend((cpu, gpu))
            state = model.new_state()
            cli.check_capacity(model, state, capacity)
            torch.cuda.synchronize()
            group.update(load_s=perf_counter() - start, resident=snapshot(),
                         runtime=cli.runtime_metadata(opts))
            trial = Trial(model, state, tok, opts, group)
            getattr(trial, stage)(*params)
            group["quality_rate"] = sum(r["task_pass"] for r in group["requests"]) / len(group["requests"])
    except BaseException as exc:
        clear_frames(exc.__traceback__)
        raise
    finally:
        trial = model = state = None
        group["released"] = q6.release(store, backends)
        q6.verify_release(group["released"])
    if group["quality_rate"] == 1:
        group["status"] = "PASS"


def main(args):
    cli.resolve_paths(args)
    cap = args.max_len
    stages = ("boundary", "needle", "perf", "stability", "reuse") if args.stage == "all" else (args.stage,)
    mins = {"boundary": 4128, "needle": 2304, "perf": 1024, "stability": 1024, "reuse": 2561}
    minimum = max(mins[stage] for stage in stages)
    check(minimum <= cap <= cli.Q7_MAX_LEN, f"Expected --max-len in {minimum}..{cli.Q7_MAX_LEN}")
    check(1 <= args.threads <= 64 and 1 <= args.prefill_chunk <= 256, "Invalid threads or chunk")
    check(args.repeats > 0 and math.isfinite(args.duration_s) and args.duration_s >= 0,
          "Invalid repeats or duration")
    check(args.binary == "q6_bridge.dll", "Expected pinned Q6 bridge")
    args.out = args.out.resolve()
    args.model, args.dll_dir = args.model.resolve(), args.dll_dir.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(status="FAIL", sessions=[], args=vars(args))
    try:
        report["dll_sha256"] = cli.verify_bridge_binary(args.dll_dir, args.binary)[1]
        spec, tok = cli.load_metadata(args.config_dir)
        # Wait for both reference processes to exit before creating the CUDA slot.
        if "boundary" in stages:
            references(args, tok, report)
        with WeightStore(args.model, rehash=args.rehash) as store:
            for stage in stages:
                if stage == "perf":
                    for capacity, size in ((1024, 513), (cap, 513), (cap, cap - 64)):
                        session(args, report, spec, tok, store, stage, capacity, size, args.repeats)
                elif stage == "reuse":
                    session(args, report, spec, tok, store, stage, cap)
                else:
                    param = dict(boundary=report.get("reference"), needle=args.quick,
                                 stability=args.duration_s)[stage]
                    session(args, report, spec, tok, store, stage, cap, param)
        check(all(g["status"] == "PASS" for g in report["sessions"]), "Q7 quality failure")
        report["status"] = "PASS"
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        data = json.dumps(report, allow_nan=False, ensure_ascii=False, default=str)
        with (args.out / "report.json").open("x", encoding="utf-8") as file:
            file.write(data)
        print(report["status"], args.out, flush=True)


if __name__ == "__main__":
    main(build_parser().parse_args())
