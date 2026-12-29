"""Check and summarize Q1 runs. Run in the Qwen4 venv to decode generated IDs."""
import argparse
import csv
import hashlib
import json
import math
import struct
from pathlib import Path
from statistics import median

from transformers import AutoTokenizer
from qwen4_download import ROOT, TARGET
from qwen4_run import BIN, validate


def check(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(rows):
    first_ms = [1000*r["first_s"] for r in rows]
    rates = [(len(r["steps"])-1)/(r["total_s"]-r["first_s"]) for r in rows
             if len(r["steps"]) > 1]
    return dict(n=len(rows), first_median_ms=median(first_ms), first_max_ms=max(first_ms),
                decode_n=len(rates), decode_median=median(rates) if rates else None,
                decode_min=min(rates, default=None))


def check_trace_nodes(traces):
    required = set("""ple_embd model.input_embed hc_init linear_attn_out-0
        ple_gate-1 ple_gated_value-1 ple_conv_out-1 indexer_k_raw-3 indexer_q-3
        indexer_k-3 indexer_score-3 indexer_top_k-3 indexer_sel-3 q_qsa-3
        attn_output-3 l_last-0 l_last-1 l_last-2 l_last-3 l_last-39 result_norm""".split())
    required.update(f"{name}-{layer}" for layer in (0, 1) for name in (
        "ffn_moe_logits", "ffn_moe_topk", "ffn_moe_weights", "ffn_moe_weights_norm",
        "ffn_moe_out", "ffn_out"))
    for step in ("0", "1"):
        found = {t["stem"].split("-", 1)[1].rsplit("-", 1)[0] for t in traces
                 if t["stem"].startswith(step + "-")}
        check(required <= found, f"missing trace nodes at {step}: {sorted(required-found)}")


def routing_check(path, traces, layer, prefill):
    """Validate the strided Top-8 view against the captured FP32 routing scores."""
    checked, maximum, norm_error = 0, 0.0, 0.0
    for step in (0, 1):
        def tensor(key):
            item, = [t for t in traces if t["stem"].startswith(f"{step}-ffn_moe_{key}-{layer}-")]
            check(item["dtype"] == ("i32" if key == "topk" else "f32"), "unexpected router dtype")
            return (path / (item["stem"]+".bin")).read_bytes(), item["strides"]
        logits, ls = tensor("logits")
        top, ts = tensor("topk")
        weights, ws = tensor("weights")
        norm, ns = tensor("weights_norm")
        for i in range(1 if step else prefill):
            scores = struct.unpack_from("<256f", logits, i*ls[1])
            actual = struct.unpack_from("<8i", top, i*ts[1])
            chosen = struct.unpack_from("<8f", weights, i*ws[2])
            normalized = struct.unpack_from("<8f", norm, i*ns[1])
            check(all(map(math.isfinite, scores+chosen+normalized)), "nonfinite router data")
            check(len(set(actual)) == 8 and all(0 <= k < 256 for k in actual), "bad expert ID")
            check([scores[k] for k in actual] == sorted(scores, reverse=True)[:8], "Top-8 mismatch")
            exps = [math.exp(v - max(scores)) for v in scores]
            denom = sum(exps)
            maximum = max(maximum, max(abs(exps[k]/denom-w) for k, w in zip(actual, chosen)))
            selected_sum = sum(exps[k] for k in actual)
            norm_error = max(norm_error, max(abs(exps[k]/selected_sum-w)
                                              for k, w in zip(actual, normalized)))
            checked += 1
    check(checked > 1 and maximum < 1e-5, "router weights do not match softmax")
    check(norm_error < 1e-5, "normalized Top-8 mismatch")
    return dict(positions=checked, max_abs=maximum, norm_max_abs=norm_error)


def summarize(args):
    validate(args.model)
    frozen = json.loads((args.inputs / "inputs.json").read_text())
    tok = AutoTokenizer.from_pretrained(ROOT / "models/Qwen4-35B-A3B/hf-metadata/tokenizer-compat",
                                        trust_remote_code=False, local_files_only=True)
    ids = {case["name"]: case["ids"] for case in frozen["cases"]}
    stops = set(frozen["eos_ids"])
    table = {}
    index = {}
    for mode in args.modes:
        path = args.run / mode
        entry = json.loads((path / "meta.json").read_text())
        check(entry["mode"] == mode and stops.issubset(entry["eog"]), f"metadata {mode}")
        if "stops" in entry:
            check(set(entry["stops"]) == stops, f"stop token mismatch {mode}")
        rows = [json.loads(line) for line in (path / "results.jsonl").read_text().splitlines()]
        labels = list(ids) if mode == "vocab" else ["zh"] if mode == "trace" else list(ids)+["zh","long"]*5
        check([row["case"] for row in rows] == labels, f"incomplete {mode}")
        for r in rows:
            name = r["case"]
            check(r["match"] and ids[name] == r["gguf_ids"], f"{mode} {name} tokenization mismatch")
            if mode == "vocab":
                continue
            generated = []
            for i, s in enumerate(r["steps"]):
                check(s["position"] == len(ids[name])+i-1, "position mismatch")
                top = s["top10"]
                check(len(top) == 10 and all(math.isfinite(v) for k,v in top)
                      and len(set(k for k, v in top)) == 10 and
                      top == sorted(top, key=lambda kv: (-kv[1], kv[0])), "top10 mismatch")
                generated.append(top[0][0])
            check(generated and not stops.intersection(generated[:-1]), "invalid stop sequence")
            check((generated[-1] in stops and r["stop"] == "eos") or
                  (r["stop"] == "length" and generated[-1] not in stops and
                   len(generated) == (2 if mode == "trace" else 64)), "stop condition")
            r["tokens"] = generated
            r["text"] = tok.decode(generated, skip_special_tokens=True)
            if mode != "trace":
                prev = index.setdefault(name, generated)
                r["first_diff"] = next((i for i, (x, y) in enumerate(zip(prev, generated)) if x != y),
                                       None if len(prev) == len(generated) else min(len(prev),len(generated)))
        if mode == "trace":
            traces = []
            for line in (path / "tensors.tsv").read_text().splitlines():
                stem, dtype, size, *shape = line.split("\t")
                data = (path / (stem+".bin")).read_bytes()
                check(int(size) == len(data) > 0, "truncated intermediate")
                traces.append(dict(stem=stem, dtype=dtype, bytes=int(size),
                                   shape=list(map(int,shape[:4])), strides=list(map(int,shape[4:])),
                                   sha256=hashlib.sha256(data).hexdigest()))
            check_trace_nodes(traces)
            entry["tensors"] = traces
            entry["router"] = {layer:routing_check(path, traces, layer, len(ids["zh"]))
                               for layer in (0, 1)}
        elif mode != "vocab":
            entry["warm"] = {name:metrics([r for r in rows[6:] if r["case"] == name])
                             for name in ("zh","long")}
            entry["outputs"] = [{k:r[k] for k in ("case","tokens","text","stop","first_diff",
                                                 "first_s","total_s")} for r in rows]
        with (args.run / (mode+".csv")).open() as f:
            linux = list(csv.DictReader(f))
        if "available_mib" in linux[0]:
            entry["wsl"] = dict(min_mib=min(int(r["available_mib"]) for r in linux),
                            **{k:int(linux[-1][k])-int(linux[0][k])
                               for k in ("pswpin","pswpout","pgmajfault")})
        host = args.run / (mode+"-host.csv")
        if host.exists():
            with host.open(encoding="utf-8-sig") as f:
                samples = list(csv.DictReader(f))
            entry["windows"] = {}
            for k in ("FreeMiB","RamMiB","CommitFreeMiB","SharedAllAdaptersMiB","TempC","PowerW"):
                values = [float(r[k]) for r in samples if r[k] and r[k].replace(".","",1).isdigit()]
                if values:
                    entry["windows"][k] = [min(values),max(values)]
        table[mode] = entry
        print(mode, len(rows), entry.get("warm"), entry.get("windows"), entry.get("wsl"))
        stamp = args.run / (mode+".binary")
        binary = ROOT/stamp.read_text() if stamp.exists() else BIN
        entry["binary"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    result = dict(
                  inputs=hashlib.sha256((args.inputs/"inputs.json").read_bytes()).hexdigest(),
                  gguf=json.loads((args.model/"verified.json").read_text()), trials=table)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--modes", nargs="+", required=True)
    p.add_argument("--model", type=Path, default=TARGET)
    p.add_argument("--inputs", type=Path, default=ROOT/"runs/q1/inputs")
    p.add_argument("--output", type=Path, required=True)
    summarize(p.parse_args())
