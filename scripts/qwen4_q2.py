"""Windows-only Q2 integration checks. Run in the Deployment q2-win venv."""
import argparse
from collections import Counter
import ctypes as C
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import gguf
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "nano-vLLM-4-Qwen4"))
from nanovllm.weights.manifest import WeightStore, PLE, REV, LOCK, placement, layout
from nanovllm.weights.bridge import Backend
from nanovllm.engine.memory_plan import Resident, MemoryPlan, MIB
from nanovllm.qwen4_config import Qwen4Spec

MODEL = ROOT / "models/Qwen4-35B-A3B/GSQ-RCO-IQ3_XXS-Q8_0"
DLL = ROOT / "runtime/b13735/win"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def memory():
    class Status(C.Structure):
        _fields_ = [("size", C.c_uint32), ("load", C.c_uint32)] + [
            (name, C.c_uint64) for name in ("total", "ram", "pf", "commit", "va", "avail", "ex")]
    status = Status()
    status.size = C.sizeof(status)
    check(C.windll.kernel32.GlobalMemoryStatusEx(C.byref(status)), "memory query")
    smi = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                   "--format=csv,noheader,nounits"], text=True)
    return dict(host=status.ram, commit=status.commit, free=min(int(smi)*MIB, torch.cuda.mem_get_info(0)[0]),
                torch_live=torch.cuda.memory_allocated(0), torch_reserved=torch.cuda.memory_reserved(0))


def reference(t, data):
    rows = np.frombuffer(data, np.uint8).reshape(-1, t.stride)
    return torch.from_numpy(gguf.dequantize(rows, gguf.GGMLQuantizationType(t.type)).copy())


def index_check(store):
    # Independently recorded remote headers from Q1, not the parser under test.
    original = {}
    for pattern in ("ISTA-DASLab*IQ3_XXS*gguf.json", "ISTA-DASLab*ngram-Q8_0.gguf.json"):
        doc = json.loads(next((ROOT/"runs").glob(pattern)).read_text())
        part = doc["fields"]["split.no"]
        check(doc["rev"] == REV and doc["head"] == LOCK[part][1], "Q1 mismatch")
        for t in doc["tensors"]:
            original[t["name"]] = (part, t["offset"], tuple(t["dims"]), t["type"], t["bytes"])
    actual = {t.name: (t.part, t.offset, t.dims, t.type, t.size) for t in store.tensors.values()}
    check(original == actual, "Q1 header disagrees")
    return len(original)


def validate_rows(store, cpu):
    rng = random.Random(42)
    results = {}
    for t in store.tensors.values():
        if placement(t.name) == "skip-mtp":
            continue
        key = t.dtype
        info = results.setdefault(key, dict(tensors=0, rows=0, max_abs=0.0))
        info["tensors"] += 1
        n = t.dims[1] if len(t.dims) > 1 else 1
        picks = sorted({0, n//2, n-1, rng.randrange(n)})
        for expert in ([0, 127, 255] if t.expert_stride else [None]):
            data = b"".join(store.rows(t.name, i, expert=expert) for i in picks)
            ref = reference(t, data)
            dec = cpu.decode(t.type, t.dims[0], data)
            err = float((ref-dec).abs().max())
            check(torch.allclose(dec, ref, rtol=1e-5, atol=1e-6), f"decode {t.name} {err}")
            info["max_abs"] = max(info["max_abs"], err)
            info["rows"] += len(picks)
        for key, (offset, count) in layout(t).items():
            check(store.rows(t.name, 0, section=key) == store.rows(t.name, offset)
                  and store.rows(t.name, count-1, section=key) == store.rows(t.name, offset+count-1),
                  f"split {t.name}")
    check(len(results) == 13, "incomplete quantization coverage")
    return results


def compare(backend, t, data, batch, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, t.dims[0], generator=gen)
    w = reference(t, data)
    ref = x @ w.T
    with backend.upload(t.type, t.dims[0], data) as op:
        stream = torch.cuda.Stream() if backend.gpu else None
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            inp = x.to(backend.device).neg().neg()
            y = op(inp)
            check(y.device == inp.device and y.dtype == torch.float32, "output device or dtype")
            result = y.cpu()
            other = op(-inp)
        # The matrix is destroyed before the second output is consumed.
    if stream is not None:
        torch.cuda.current_stream().wait_stream(stream)
    check(torch.allclose(result, -other.cpu(), rtol=1e-4, atol=1e-5), "reuse mismatch")
    try:
        op(inp)
    except RuntimeError:
        pass
    else:
        raise ValueError("closed matrix was usable")
    delta = ref - result
    rel = float(delta.norm() / ref.norm().clamp_min(1e-12))
    cosine = float(torch.nn.functional.cosine_similarity(ref.flatten(), result.flatten(), dim=0))
    check(rel < 0.04 and cosine > 0.999, f"matmul {t.name}: {rel} {cosine}")
    return dict(name=t.name, dtype=t.dtype, device=str(backend.device), n=op.n, k=op.k,
                batch=batch, max_abs=float(delta.abs().max()), rel_l2=rel, cosine=cosine,
                packed=len(data), allocated=op.allocated, d2d_bytes=(x.numel()+ref.numel())*4 if stream else 0)


def operators(store, cpu, gpu):
    done, results = set(), []
    for t in store.tensors.values():
        routed = placement(t.name) == "cpu-expert"
        if not (routed or (placement(t.name) == "cuda" and t.type not in (0, 30))):
            continue
        if t.dtype in done:
            continue
        done.add(t.dtype)
        n = min(t.dims[1], 512)
        data = store.rows(t.name, 0, n, expert=0 if routed else None)
        for b in (1, 128):
            for backend in ([cpu] if routed else [cpu, gpu]):
                record = compare(backend, t, data, b, 77+b)
                results.append(record)
                print(record["device"], t.dtype, b, "rel_l2", record["rel_l2"], flush=True)
    check(len(results) == 32, "unexpected operator coverage")
    return results


def experts(store, cpu):
    # Representative complete projections, without executing the router or fusing MoE.
    result = []
    for layer, expert in ((0, 0), (1, 255)):
        for proj in ("gate", "up", "down"):
            t = store.tensors[f"blk.{layer}.ffn_{proj}_exps.weight"]
            data = store.rows(t.name, 0, t.dims[1], expert=expert)
            for b in (1, 128):
                result.append(dict(compare(cpu, t, data, b, 1000+layer+b), expert=expert))
    return result


def guards(store, gpu):
    t = store.tensors["blk.0.ffn_gate_shexp.weight"]
    data = store.rows(t.name, 0, 32)
    bad = [torch.ones(1, 2048), torch.ones(1, 2048, device="cuda", dtype=torch.float16),
           torch.ones(2, 4096, device="cuda")[:, ::2], torch.ones(1, 32, device="cuda"),
           torch.ones(1, 2048, device="cuda", requires_grad=True),
           torch.ones(129, 2048, device="cuda")]
    with gpu.upload(t.type, t.dims[0], data) as op:
        for x in bad:
            try:
                op(x)
            except ValueError:
                continue
            raise ValueError("accepted invalid input")
    with Backend(DLL, "cuda:0") as temp:
        pending = temp.upload(t.type, t.dims[0], data)
        output = pending(torch.ones(1, 2048, device="cuda"))
    check(not temp.weights and not pending.ptr and torch.isfinite(output).all(), "ownership")
    kernel = C.WinDLL("kernel32")
    get = kernel.GetModuleHandleW
    get.argtypes, get.restype = [C.c_wchar_p], C.c_void_p
    paths = {}
    filename = kernel.GetModuleFileNameW
    filename.argtypes = [C.c_void_p, C.c_wchar_p, C.c_uint32]
    for name in ("libomp.dll", "libiomp5md.dll", "ggml-cuda.dll", "ggml-cpu-zen4.dll"):
        buf = C.create_unicode_buffer(4096)
        h = get(name)
        check(h and filename(h, buf, len(buf)), f"missing {name}")
        paths[name] = buf.value
    check(Path(paths["libomp.dll"]).samefile(DLL/"q2/libomp.dll"), "second OpenMP runtime")
    check(Path(paths["libiomp5md.dll"]).samefile(Path(torch.__file__).parent/"lib/libiomp5md.dll"),
          "unexpected OpenMP provider")
    return dict(rejected=len(bad), backend_cleanup=True, loaded=paths)


def residency(store, gpu):
    before = memory()
    plan = MemoryPlan.for_store(store, backend=gpu)
    print("preflight", before, plan.items(), flush=True)
    plan.require(before["free"], before["host"], before["commit"])
    ple = store.ple_reads
    with Resident(store, gpu, before["host"], before["commit"], before["free"]) as resident:
        count = len(resident.weights)
        allocated = sum(w.allocated for w in resident.weights.values())
        check(count == 760 and allocated == plan.weights,
              f"resident allocations count={count}, actual={allocated}, plan={plan.weights}")
        check(resident.rope.cos_sin_cache.shape[0] == 1024, "unbounded RoPE")
        after = memory()
        # Exercise real, full widths with fresh FP32 inputs. No PLE lookup or expert read.
        checked = []
        for name in ("blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight",
                     "blk.0.ffn_gate_shexp.weight", "blk.3.attn_q.weight",
                     "blk.3.attn_output.weight", "output.weight"):
            mat = resident.weights[name]
            x = torch.randn(1, mat.k, device="cuda:0")
            y = mat(x)
            check(tuple(y.shape) == (1, mat.n) and torch.isfinite(y).all(), name)
            t = store.tensors[name]
            ids = [0, mat.n//2, mat.n-1]
            data = b"".join(store.rows(name, i) for i in ids)
            w = reference(t, data)
            diff = (w @ x.cpu().flatten() - y[0, ids].cpu()).abs()
            # Scale each projection error by the reference row norm.
            scaled = float((diff / w.norm(dim=1).clamp_min(1e-9)).max())
            check(scaled < 0.12, f"resident projection {name}: {scaled}")
            checked.append([name, mat.n, scaled])
            del x, y
        check(store.ple_reads == ple, "warmup contaminated PLE")
        warm = memory()
        check(min(after["free"], warm["free"]) >= plan.reserve, "insufficient GPU reserve")
    released = memory()
    check(released["torch_live"] == before["torch_live"], "Torch storage retained")
    return dict(plan=plan.items(), blocks=plan.blocks, count=count, packed_allocated=allocated,
                before=before, after_load=after, warm=warm, released=released, projections=checked,
                warmup_ple_rows=store.ple_reads-ple)


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.cuda.set_device(0)
    check(not any(x in sys.modules for x in ("triton", "flash_attn")), "legacy import")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    result = dict(revision=REV, torch=str(torch.__version__), python=sys.version,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), initial=memory(),
                  rehash=not args.header_only,
                  dll=hashlib.sha256((DLL/"q2_bridge.dll").read_bytes()).hexdigest())
    spec = Qwen4Spec.parse(json.loads((MODEL.parent/"hf-metadata/config.json").read_text()))
    result["layers"] = dict(Counter(spec.layers))
    with WeightStore(MODEL, rehash=not args.header_only) as store:
        result["directories"] = index_check(store)
        entries = list(store.describe())
        result["roles"] = dict(Counter(t["role"] for t in entries))
        (out/"directory.json").write_text(json.dumps(entries, indent=2))
        print("directory", result, flush=True)
        with Backend(DLL, "cpu") as cpu, Backend(DLL, "cuda:0") as gpu:
            result["guards"] = guards(store, gpu)
            result["rows"] = validate_rows(store, cpu)
            print("decode", result["rows"], flush=True)
            result["matmul"] = operators(store, cpu, gpu)
            result["experts"] = experts(store, cpu)
            (out/"operators.json").write_text(json.dumps(result, indent=2))
        result["after_ops"] = memory()
        result["cycles"] = []
        for _ in range(args.cycles):
            with Backend(DLL, "cuda:0") as gpu:
                report = residency(store, gpu)
            report["after_close"] = memory()
            result["cycles"].append(report)
            print("resident", report, flush=True)
    result["seconds"] = time.perf_counter()-start
    (out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("PASS", result["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cycles", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--header-only", action="store_true", help="Skip payload rehash after a full verification")
    run(p.parse_args())
