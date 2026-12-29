"""Windows Q4 four-layer correctness and latency measurements."""
import argparse
from concurrent.futures import CancelledError
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from threading import Event
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from qwen4_q2 import MODEL, check, memory
from nanovllm.models.qwen4_unit import Qwen4FourLayerUnit
from nanovllm.weights.grouped import GroupedBackend, ResidentV3
from nanovllm.weights.manifest import LOCK, REV, WeightStore

MODULES = ("embed_ms", "ple_ms", "hc_ms", "gdn_ms", "qsa_ms", "moe_ms")
INPUTS_SHA = "153bc3ddfc69ef351bb3bad5695d6daa407cf62236be7833b23daacbe95b2806"
TRACE_LIMIT = 0.05
FIXED_CHUNK_LIMIT = 0.01
FREE_CHUNK_LIMIT = 0.025
FREE_CHUNK_COSINE = 0.999


def deployment():
    if (REPO.parent / "runs/q3/verification.json").is_file():
        return REPO.parent
    common = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        text=True).strip()
    return Path(common).parent.parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_trace(folder, frozen, hashes=None):
    result = json.loads((folder / "results.jsonl").read_bytes())
    ids = result["gguf_ids"]
    name = result["case"]
    check(result["match"] and ids == frozen[name][:len(ids)] and len(result["steps"]) >= 2, folder)
    check([s["position"] for s in result["steps"][:2]] == [len(ids)-1, len(ids)], folder)
    token = result["steps"][0]["top10"][0][0]
    nodes = [{}, {}]
    seen = set()
    for line in (folder / "tensors.tsv").read_text(encoding="utf8").splitlines():
        stem, dtype, size, *layout = line.split("\t")
        check(stem not in seen and Path(stem).name == stem, stem)
        seen.add(stem)
        raw = (folder / (stem + ".bin")).read_bytes()
        check(len(raw) == int(size), stem)
        if hashes is not None:
            check(digest(raw) == hashes[stem], stem)
        step, key = stem.rsplit("-", 1)[0].split("-", 1)
        if step not in ("0", "1"):
            continue
        phase = nodes[int(step)]
        if key.startswith("hc_mixed-"):
            key += "-ffn" if key + "-attn" in phase else "-attn"
        check(key not in phase, stem)
        dims = list(map(int, layout))
        kind = {"f32": "<f4", "f16": "<f2", "i32": "<i4"}[dtype]
        array = np.ndarray(dims[:4][::-1], kind, buffer=raw, strides=dims[4:][::-1])
        # GGML stores the fastest axis first. Preserve the token axis on decode.
        phase[key] = torch.from_numpy(array[0].copy())
    if hashes is not None:
        check(seen == hashes.keys(), "Incomplete frozen trace")
    return ids, token, nodes, len(seen)


def preflight(runs, dll):
    lock = json.loads((runs / "q3/verification.json").read_bytes())
    sha = digest((dll / "q3_bridge.dll").read_bytes())
    check(sha == lock["accepted"] == lock["control"], "Q3 bridge SHA-256")
    check(lock["rev"] == REV and lock["sha256"] == [item[-1] for item in LOCK], "Model lock")
    inputs = runs / "q1/inputs"
    raw = (inputs / "inputs.json").read_bytes()
    check(digest(raw) == INPUTS_SHA, "Frozen inputs.json")
    frozen = {}
    for case in json.loads(raw)["cases"]:
        name = case["name"]
        check((inputs / (name + ".txt")).read_bytes() == case["rendered"].encode(), name)
        ids = list(map(int, (inputs / (name + ".ids")).read_text().split()))
        check(ids == case["ids"], name)
        frozen[name] = ids
    traces = {}
    counts = {}
    for key in ("reference", "sequence"):
        spec = lock[key]
        ids, token, nodes, counts[key] = load_trace(
            runs / "q3" / key / "trace", frozen, spec["hashes"])
        check(ids == frozen[spec["case"]][:spec["tokens"]] and len(ids) == spec["tokens"], key)
        traces[key] = (ids, token, nodes)
    check(len(traces["reference"][0]) == 128 and traces["reference"][1] == 1710, "Q3 input")
    ids, token, audit, count = load_trace(runs / "q1/audit/trace", frozen)
    check(len(ids) == 33 and (ids, token) == traces["sequence"][:2], "Q1 input")
    # Q1 omitted the HC feeds. Use the matching frozen Q3 sequence for those only.
    for target, source in zip(audit, traces.pop("sequence")[2]):
        target.update({key: value for key, value in source.items() if key.startswith("hc_mixed-")})
    traces["audit"] = (ids, token, audit)
    report = dict(dll_sha256=sha, input_sha256=INPUTS_SHA, frozen_cases=len(frozen),
                  verified_trace_tensors=counts, audit_tensors=count, revision=REV,
                  audit_hc_source="q3/sequence/trace")
    return traces, report, lock["tensors"]


def error(actual, expected):
    a, b = actual.cpu().float(), expected.cpu().float()
    check(a.shape == b.shape, f"Shape mismatch {a.shape} vs {b.shape}")
    check(torch.isfinite(a).all() and torch.isfinite(b).all(), "Non-finite comparison")
    diff = a - b
    return dict(rel=float(diff.norm() / b.norm().clamp_min(1e-9)),
                max_abs=float(diff.abs().max()),
                cosine=float(F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0)))


def compare_node(key, actual, ref, start):
    a = actual.cpu()
    if key == "indexer_k-3":
        ref = ref[:len(a), 0]
    elif key == "indexer_score-3":
        ref = ref[0, :, :a.size(1)]
        check(torch.equal(a.isfinite(), ref.isfinite()), "Indexer score support")
        return error(a[a.isfinite()], ref[ref.isfinite()])
    elif key == "indexer_top_k-3":
        # Decode interleaves valid IDs and padding across lanes. Compare membership
        # over all ranks, using an extra column for IDs outside the causal range.
        ref = ref[0, :len(a)]
        valid = (torch.arange(len(a)) + start + 1) // 4
        width = int(valid.max())

        def membership(ids):
            eligible = (ids >= 0) & (ids < valid[:, None])
            indices = ids.long().masked_fill(~eligible, width)
            present = torch.zeros(len(a), width + 1, dtype=torch.bool)
            return present.scatter_(1, indices, True)[:, :width]

        actual_set, ref_set = membership(a), membership(ref)
        metrics = error(actual_set, ref_set) if width else dict(rel=0., max_abs=0., cosine=1.)
        metrics["set_agreement"] = float((actual_set == ref_set).all(dim=1).float().mean())
        return metrics
    elif key == "indexer_sel-3":
        # The trace stores unfinished groups in a separate tail area.
        mask = ref[0, :len(a)]
        check(((mask == 0) | torch.isneginf(mask)).all(), "Invalid reference mask")
        raw = mask.isfinite()
        expected = torch.zeros_like(raw)
        selected = a.isfinite()
        check(((a == 0) | torch.isneginf(a)).all(), "Invalid unit mask")
        for row in range(len(a)):
            end = start + row + 1
            first = end // 4 * 4
            # Full eight-query groups reserve three tail slots per query.
            # A partial final group uses contiguous cache positions.
            if start:
                tail = 256
            elif row // 8 == len(a) // 8:
                tail = first
            else:
                tail = (row // 8) * 8 + 8 + (row % 8) * 3
            expected[row, :first] = selected[row, :first]
            expected[row, tail:tail + end - first] = selected[row, first:end]
            check(not selected[row, end:].any(), "Future positions in unit mask")
        metrics = error(expected, raw)
        metrics["mask_agreement"] = float((raw == expected).float().mean())
        metrics["raw_mask_agreement"] = float((selected == raw[:, :a.size(1)]).float().mean())
        metrics["selected_count_agreement"] = float((selected.sum(1) == raw.sum(1)).float().mean())
        return metrics
    else:
        if key == "q_qsa-3":
            ref = ref[:len(a)]
        ref = ref.reshape(a.shape)
    return error(a, ref)


def align(unit, trace):
    ids, token, phases = trace
    state = unit.new_state()
    report = dict(prefill_tokens=len(ids), decode_token=token, phases={})
    for name, inputs, expected in zip(("prefill", "decode"), (ids, [token]), phases):
        start = state.seq_len
        _, nodes = unit.forward(inputs, state, record_nodes=True)
        check(len(nodes) == 25, "Missing trace nodes")
        metrics = {key: compare_node(key, value, expected[key], start) for key, value in nodes.items()}
        report["phases"][name] = metrics
        print(name, "l_last rel", [round(metrics[f"l_last-{i}"]["rel"], 6) for i in range(4)],
              "mask", metrics["indexer_sel-3"]["mask_agreement"], flush=True)
    return report


def snapshot(state):
    tensors = [state.ple.conv_state, state.qsa.k_cache, state.qsa.v_cache,
               state.qsa.indexer_k_raw, state.qsa.indexer_k_pooled]
    for gdn in state.gdn.values():
        tensors.extend([gdn.conv_state, gdn.recurrent_state])
    return (state.seq_len, state.qsa.seq_len, state.ple.prev_tokens,
            tuple(t.cpu().clone() for t in tensors))


def route_diagnostics(reference, parts, start):
    flips = []
    for layer, (ids, _) in reference[2].items():
        other = torch.cat([part[2][layer][0] for part in parts])
        changed = (ids.sort(1).values != other.sort(1).values).any(1)
        if not changed.any():
            continue
        key = f"router_logits-{layer}"
        logits = torch.cat([part[1][key] for part in parts])
        margins = []
        for scores in (reference[1][key], logits):
            top = scores[changed].topk(9, dim=1).values
            margins.append((top[:, 7] - top[:, 8]).tolist())
        for row, whole_gap, split_gap in zip(changed.nonzero().flatten().tolist(), *margins):
            flips.append(dict(layer=layer, position=start + row,
                              whole_logit_gap=whole_gap, split_logit_gap=split_gap))
    return dict(router_set_flips=len(flips), router_flip_positions=flips,
                router_min_gap=min((min(f["whole_logit_gap"], f["split_logit_gap"])
                                    for f in flips), default=None))


def isolation(unit, trace, store):
    ids, token, _ = trace
    whole, fixed, split = unit.new_state(), unit.new_state(), unit.new_state()
    reference = unit.forward(ids, whole, record_routes=True, record_nodes=True)
    continuation = unit.forward([token], whole, record_routes=True, record_nodes=True)
    a = reference[0]
    fixed_parts, free_parts = [], []
    for start, end in ((0, 13), (13, 20), (20, 33)):
        routes = {layer: (indices[start:end], prob[start:end])
                  for layer, (indices, prob) in reference[2].items()}
        fixed_parts.append(unit.forward(ids[start:end], fixed, fixed_routes=routes))
        free_parts.append(unit.forward(ids[start:end], split, record_routes=True, record_nodes=True))
    fixed_prefill = error(torch.cat(fixed_parts), a)
    fixed_decode = error(unit.forward([token], fixed, fixed_routes=continuation[2]), continuation[0])
    prefill = error(torch.cat([part[0] for part in free_parts]), a)
    prefill.update(route_diagnostics(reference, free_parts, 0))
    free_decode = unit.forward([token], split, record_routes=True, record_nodes=True)
    decode = error(free_decode[0], continuation[0])
    decode.update(route_diagnostics(continuation, [free_decode], len(ids)))
    baseline = snapshot(whole)
    before = memory()
    leases = store.leases
    last = unit.blocks[3]
    original = last.moe
    for failure in (CancelledError, RuntimeError):
        event = Event()

        def interrupt(x, cancel):
            output = original(x, cancel=cancel)
            if failure is RuntimeError:
                raise RuntimeError("Q4 injected failure")
            cancel.set()
            return output

        with patch.object(last, "moe", interrupt):
            try:
                unit.forward(ids[::-1], whole, cancel=event)
            except failure as exc:
                if failure is RuntimeError and str(exc) != "Q4 injected failure":
                    raise
            else:
                raise AssertionError("Missing injected failure")
        current = snapshot(whole)
        check(current[:3] == baseline[:3] and all(torch.equal(x, y)
              for x, y in zip(baseline[3], current[3])), "Slot mutation after failure")
        check(store.leases == leases, "Expert lease leak")
    torch.cuda.synchronize()
    after = memory()
    check(after["torch_live"] == before["torch_live"], "Live CUDA allocation leak")
    whole.reset()
    replay = error(unit.forward(ids, whole), a)
    check(replay["max_abs"] <= 1e-6, "A/B/A replay mismatch")
    return dict(prefill=prefill, decode=decode, fixed_route_prefill=fixed_prefill,
                fixed_route_decode=fixed_decode, replay=replay, cancelled=True,
                exception=True, before=before, after=after, leases=leases)


def timed(unit, ids, state):
    torch.cuda.synchronize()
    start = perf_counter()
    _, stats = unit.forward(ids, state, profile=True)
    torch.cuda.synchronize()
    stats["wall_ms"] = (perf_counter() - start) * 1000
    stats["expert_bytes"] = sum(layer["bytes"] for layer in stats["moe_stats"])
    stats["read_bytes"] = stats["store_read_bytes"] + stats["expert_bytes"]
    return stats


def summarize(samples):
    times = [sample["wall_ms"] for sample in samples]
    return dict(samples=samples, median_ms=median(times), max_ms=max(times),
                p95_ms=float(np.percentile(times, 95)),
                module_mean_ms={key: mean(s[key] for s in samples) for key in MODULES},
                ple_reads=sum(s["ple_reads"] for s in samples),
                read_bytes=sum(s["read_bytes"] for s in samples))


def experiment(unit, store, traces, report):
    ids, token, _ = traces["reference"]
    state = unit.new_state()
    report["cold"] = {}
    for name, inputs in (("prefill", ids), ("decode", [token])):
        stats = timed(unit, inputs, state)
        stats["memory"] = memory()
        report["cold"][name] = stats
        print("cold", name, round(stats["wall_ms"], 2), "ms", flush=True)
    report["alignment"] = {name: align(unit, trace) for name, trace in traces.items()}
    report["isolation"] = isolation(unit, traces["audit"], store)
    state.reset()
    timed(unit, ids, state)
    samples = []
    for _ in range(5):
        state.reset()
        samples.append(timed(unit, ids, state))
    report["prefill"] = summarize(samples)
    timed(unit, [token], state)
    report["decode"] = summarize([timed(unit, [item], state) for item in ids[:32]])
    report["decode"]["token_ids"] = ids[:32]
    check(state.seq_len == len(ids) + 33, "Decode state length")
    print("steady ms", report["prefill"]["median_ms"], report["decode"]["median_ms"], flush=True)


def validate(report):
    failures = []
    for name, trace in report["alignment"].items():
        for phase, nodes in trace["phases"].items():
            for key, metrics in nodes.items():
                if (metrics["rel"] > TRACE_LIMIT or metrics.get("set_agreement", 1) != 1
                        or metrics.get("mask_agreement", 1) != 1
                        or metrics.get("selected_count_agreement", 1) != 1):
                    failures.append(f"{name}/{phase}/{key}")
    for key in ("prefill", "decode"):
        free = report["isolation"][key]
        if free["rel"] > FREE_CHUNK_LIMIT or free.get("cosine", 0) < FREE_CHUNK_COSINE:
            failures.append("chunk/" + key)
        fixed_key = "fixed_route_" + key
        fixed = report["isolation"].get(fixed_key)
        if fixed is None or fixed["rel"] > FIXED_CHUNK_LIMIT:
            failures.append("chunk/" + fixed_key)
    return failures


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    root = deployment() if args.runs is None else args.runs.resolve().parent
    runs = args.runs or root / "runs"
    model = args.model or root / "models" / MODEL.parent.name / MODEL.name
    dll = root / "runtime/b13735/win"
    traces, verified, count = preflight(runs, dll)
    torch.set_num_threads(1)
    torch.manual_seed(43)
    torch.cuda.set_device(0)
    report = dict(preflight=verified, torch=str(torch.__version__), initial=memory(),
                  limits=dict(trace_rel=TRACE_LIMIT, fixed_chunk_rel=FIXED_CHUNK_LIMIT,
                              free_chunk_rel=FREE_CHUNK_LIMIT, free_chunk_cosine=FREE_CHUNK_COSINE))
    torch.randn(128, 2048, device="cuda") @ torch.randn(2048, 256, device="cuda")
    torch.cuda.synchronize()
    report["primed"] = memory()
    with ExitStack() as stack:
        store = stack.enter_context(WeightStore(model, rehash=args.rehash))
        check(len(store.tensors) == count, "Tensor count")
        verified.update(headers=len(LOCK), tensors=count, full_rehash=args.rehash, status="PASS")
        print("verified", verified["verified_trace_tensors"], "headers", len(LOCK), flush=True)
        cpu = stack.enter_context(GroupedBackend(dll, "cpu"))
        gpu = stack.enter_context(GroupedBackend(dll, "cuda:0"))
        resident = stack.enter_context(ResidentV3(store, gpu, memory()))
        leases = store.leases
        with Qwen4FourLayerUnit.from_resident(store, resident, cpu) as unit:
            check(store.leases == leases + 4, "Expert handle count")
            report["resident"] = memory()
            experiment(unit, store, traces, report)
        check(store.leases == leases, "Four-layer lease leak")
        report["arena"] = dict(cpu=cpu.info(), gpu=gpu.info())
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    report["released"] = memory()
    report["released"].update(leases=store.leases, cpu_arena=bool(cpu.arena), gpu_arena=bool(gpu.arena))
    check(not store.leases and not cpu.children and not gpu.children and not cpu.arena
          and not gpu.arena and report["released"]["torch_live"] == report["primed"]["torch_live"],
          "Unreleased resources")
    report["failures"] = validate(report)
    report["status"] = "FAIL" if report["failures"] else "PASS"
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    check(not report["failures"], report["failures"])
    print("PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rehash", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--runs", type=Path)
    main(parser.parse_args())
