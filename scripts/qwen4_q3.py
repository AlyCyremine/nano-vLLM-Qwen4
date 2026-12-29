"""Q3 correctness and timing suite. Run via qwen4_q2_trials.ps1 -Task q3."""
import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from threading import Event
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_q2 import DLL, MODEL, ROOT, MIB, check, memory, reference, WeightStore, Resident
from nanovllm.weights.bridge import library
from nanovllm.weights.grouped import GroupedBackend, ExpertLayer, ResidentV3
from nanovllm.layers.qwen4_moe import route, shared, Qwen4MoE
from nanovllm.weights.manifest import REV, PLE, placement

TRACE = ROOT/"runs/q3/reference/trace"
BUDGET = 1024*MIB//40


def captured(layer, n):
    step = {128: "0", 1: "1"}[n]
    records = {}
    for line in (TRACE/"tensors.tsv").read_text().splitlines():
        stem, dtype, size, *dims = line.split("\t")
        phase, name = stem.rsplit("-", 1)[0].split("-", 1)
        if phase != step or not name.endswith(f"-{layer}"):
            continue
        key = name.rsplit("-", 1)[0]
        if key not in ("hc_mixed", "ffn_moe_logits", "ffn_moe_topk", "ffn_moe_weights_norm",
                       "ffn_moe_out", "shared_expert_gate_sigmoid", "ffn_shexp_gated", "ffn_out"):
            continue
        raw = (TRACE/(stem+".bin")).read_bytes()
        numbers = list(map(int, dims))
        check(len(raw) == int(size) and numbers[1] == n and numbers[2:4] == [1, 1], stem)
        matrix = np.ndarray((n, numbers[0]), {"f32":"<f4", "i32":"<i4"}[dtype],
                            buffer=raw, strides=(numbers[5], numbers[4]))
        records.setdefault(key, []).append(torch.from_numpy(matrix.copy()))
    check(len(records)==8 and len(records["hc_mixed"])==2, "missing reference")
    # The second occurrence feeds FFN, the first feeds attention.
    return {key: rows[-1] for key, rows in records.items()}


def error(a, b, limit=0.05):
    a, b = a.cpu().float(), b.cpu().float()
    check(a.shape == b.shape, f"shape {a.shape} vs {b.shape}")
    diff = a-b
    rel = float(diff.norm()/b.norm().clamp_min(1e-9))
    check(rel <= limit, f"relative error {rel} > {limit}")
    return dict(rel=rel, max_abs=float(diff.abs().max()),
                cosine=float(F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0)))


def fp32(store, layer, x, ids, prob):
    # Independent NumPy GGUF decoders, no GGML graph or packed matmul.
    y = torch.zeros_like(x)
    for j, idx in enumerate(ids[0].tolist()):
        def project(name, a):
            t = store.tensors[f"blk.{layer}.ffn_{name}_exps.weight"]
            w = reference(t, store.rows(t.name, 0, t.dims[1], expert=idx))
            return F.linear(a,w)
        h = F.silu(project("gate", x))*project("up", x)
        y.add_(project("down", h)*prob[0,j])
    return y


def check_route(resident, layer, rec):
    x = rec["hc_mixed"].cuda()
    logits, ids, p = route(x, resident.dense[f"blk.{layer}.ffn_gate_inp.weight"])
    gate, common = shared(resident, layer, x)
    actual = ids.cpu()
    expected = rec["ffn_moe_topk"]
    order = (actual != expected).any(1)
    mismatch = (actual.sort(1).values != expected.sort(1).values).any(1)
    gap = rec["ffn_moe_logits"].topk(9).values
    margins = gap[:,7]-gap[:,8]
    result = dict(logits=error(logits,rec["ffn_moe_logits"],1e-4),
                  set_diff=int(mismatch.sum()), order_diff=int(order.sum()),
                  min_margin=float(margins.min()), diff_positions=torch.where(order)[0].tolist(),
                  gate=error(gate[:,None],rec["shared_expert_gate_sigmoid"],1e-4),
                  shared=error(common,rec["ffn_shexp_gated"]))
    print("route", layer, len(x), result, flush=True)
    check(not mismatch.any(), "router selected different experts")
    # Compare probabilities by expert identity, and retain the raw order mismatch.
    align = (expected[:,:,None] == actual[:,None,:]).int().argmax(2)
    result["prob"] = error(p.cpu().gather(1,align),rec["ffn_moe_weights_norm"],1e-4)
    result["differences"] = [dict(position=i, ref=expected[i].tolist(), torch=actual[i].tolist(),
                                  ref_logits=rec["ffn_moe_logits"][i,expected[i]].tolist(),
                                  torch_logits=logits.cpu()[i,expected[i]].tolist()) for i in result["diff_positions"]]
    return result, common.cpu()


def test_layer(store, resident, cpu, gpu, layer):
    results = {}
    with ExpertLayer(store,cpu,layer) as host, ExpertLayer(store,gpu,layer,BUDGET) as dev:
        check(all(not a.flags.writeable for a in host.arrays), "mapping writable")
        for n in (1,128):
            rec = captured(layer,n)
            r, common = check_route(resident,layer,rec)
            x, ids, p = rec["hc_mixed"],rec["ffn_moe_topk"],rec["ffn_moe_weights_norm"]
            # Test-only rerun via Q2 GGML FP32 to separate loader errors from matmul arithmetic.
            router = resident.dense[f"blk.{layer}.ffn_gate_inp.weight"].cpu()
            with gpu.upload(0,2048,router.numpy().tobytes()) as probe:
                baseline = probe(x.cuda()).cpu()
            r["ggml_probe"] = error(baseline,rec["ffn_moe_logits"],1e-5)
            check(torch.equal(baseline.softmax(1).topk(8).indices,ids),"GGML probe rank")
            r["torch_vs_double"] = error((x.cuda() @ router.cuda().T),x.double() @ router.double().T,1e-5)
            target = rec["ffn_moe_out"]
            for name, engine in (("cpu",host),("gpu",dev)):
                out, stats = engine(x,ids,p)
                print("routed", name, layer, n, float((out-target).norm()/target.norm()), flush=True)
                r[name] = dict(routed=error(out,target), summed=error(out+common,rec["ffn_out"]))
                if n==1:
                    if name=="cpu":
                        independent = fp32(store, layer, x, ids, p)
                    r[name]["fp32"] = error(out,independent)
                real, _ = Qwen4MoE(resident,engine)(x.cuda())
                r[name]["actual"] = error(real,rec["ffn_out"])
            results[n] = r
        x = torch.randn(1,2048)
        ids = torch.arange(8,dtype=torch.int32).view(1,8)
        p = torch.softmax(torch.arange(8,dtype=torch.float32)/8,0).view(1,8)
        ref = fp32(store,layer,x,ids,p)
        results["fixed"] = {key:error(engine(x,ids,p)[0],ref) for key,engine in (("cpu",host),("gpu",dev))}
    return results


def check_loader():
    dll = library(DLL,"q3_bridge.dll")
    h = C.c_void_p()
    bad = dll.q2_open(str(DLL/"missing-q3-plugins").encode(),0,1,C.byref(h))
    check(bad and not h.value, "invalid plugin path accepted")


def main(args):
    args.out.mkdir(exist_ok=False,parents=True)
    check_loader()
    default_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(43)
    torch.cuda.set_device(0)
    meta = dict(revision=REV, torch=str(torch.__version__), cpu_default=default_threads,
                initial=memory(), dll=hashlib.sha256((DLL/"q3_bridge.dll").read_bytes()).hexdigest())
    print(meta, flush=True)
    if args.task=="q3":
        # Initialize the library workspace so it is not attributed to model storage.
        torch.randn(128,2048,device="cuda") @ torch.randn(2048,256,device="cuda")
        torch.cuda.synchronize()
        meta["primed"] = memory()
    with WeightStore(MODEL,rehash=False) as store, GroupedBackend(DLL,"cpu") as cpu, GroupedBackend(DLL,"cuda:0") as gpu:
        if args.task=="control":
            meta["memory"] = control(store,gpu)
        else:
            with ResidentV3(store,gpu,memory()) as resident:
                meta["bank"] = dict(packed=len(resident.bank.ts), packed_bytes=resident.bank.allocated.value,
                                    torch=len(resident.dense), dense_bytes=sum(t.nbytes for t in resident.dense.values()),
                                    live=memory())
                print("resident",meta["bank"],flush=True)
                meta["checks"] = {i:test_layer(store,resident,cpu,gpu,i) for i in (0,1)}
                if args.task=="q3":
                    experiments(args.out,meta,store,resident,cpu,gpu,default_threads)
        meta["scratch"] = dict(cpu=cpu.info(), gpu=gpu.info())
    meta["released"] = memory()
    (args.out/"summary.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print("PASS",meta["scratch"],flush=True)


def samples(fn, repeats=9, warm=2):
    # All operations are single-request, report host wall and current stream interval separately.
    def once():
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        start = perf_counter()
        value = fn()
        t1.record()
        t1.synchronize()
        elapsed = (perf_counter()-start)*1000
        return elapsed, t0.elapsed_time(t1), value
    for _ in range(warm):
        once()
    data = [once()[:2] for _ in range(repeats)]
    return dict(n=repeats, median_ms=median(r[0] for r in data), max_ms=max(r[0] for r in data),
                stream_interval_ms=median(r[1] for r in data), raw_ms=[r[0] for r in data])


def control(store, gpu):
    # Each trial keeps the same live arena. Change only the weight storage policy.
    import gc
    records = []
    linear = "blk.0.ffn_gate_shexp.weight"
    x = torch.randn(1,2048,device="cuda")
    for policy in ("old","split","group","group","split","old"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        before = memory()
        with ExitStack() as stack:
            if policy=="old":
                resident = stack.enter_context(Resident(store,gpu,before["host"],before["commit"],before["free"]))
                nalloc = len(resident.weights)
                fn = lambda: resident.weights[linear](x)
            elif policy=="group":
                resident = stack.enter_context(ResidentV3(store,gpu,before))
                nalloc = 1
                # The exact same shape, including allocation of the caller's Torch output.
                fn = lambda: resident.bank.linear(linear,x)
            else:
                # Same native tensors and pools as V3, separate GGML buffers.
                resident = stack.enter_context(ResidentV3(store,gpu,before,grouped=False))
                nalloc = len(resident.separate)
                fn = lambda: resident.separate[linear](x)
            torch.cuda.synchronize()
            after = memory()
            item = dict(policy=policy, buffers=nalloc, before=before, loaded=after,
                        delta=(before["free"]-after["free"])/MIB)
            check(after["free"] >= 1280*MIB, "insufficient desktop reserve")
            value = fn()
            if not records:
                ref = value.cpu()
            item["linear_check"] = error(value,ref,1e-6)
            del value
            item["linear"] = samples(fn,30,5)
            item["after"] = memory()
            del fn
        del resident
        torch.cuda.synchronize()
        item["released"] = memory()
        print("control",policy,item["delta"],item["linear"]["median_ms"],flush=True)
        records.append(item)
    return records


def boundaries(store, gpu):
    # Six real graph invocations including a forced eviction, two callers and cancellation.
    x = torch.randn(1,2048)
    ids = torch.arange(8,dtype=torch.int32).view(1,8)
    p = torch.full((1,8),1/8)
    for budget in (0,1):
        with ExpertLayer(store,gpu,0,budget) as e:
            a, _ = e(x,ids,p)
            b, s = e(x,ids,p)
            check(not e.retain and s["hits"]==0 and s["misses"]==8, "staging retained")
            error(a,b,1e-6)
    with ExpertLayer(store,gpu,0,8*e.stride) as e:
        try:
            store.close()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("mmap unpinned")
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(e,x,ids,p) for _ in range(2)]
            pair = [j.result() for j in jobs]
        check(sum(j[1]["misses"] for j in pair)==8 and sum(j[1]["hits"] for j in pair)==8,
              "concurrent refill")
        error(pair[0][0],pair[1][0],1e-6)
        event = Event()
        event.set()
        try:
            e(x,ids+8,p,event)
        except CancelledError:
            pass
        else:
            raise RuntimeError("missed cancellation")
        check(e(x,ids,p)[1]["hits"]==8, "cancel changed cache")
        check(e(x,ids+8,p)[1]["evictions"]==8, "missing eviction")
        error(e(x,ids,p)[0],a,1e-6)
        for bad in (-1,256,0):
            try:
                e(x.repeat(128,1),torch.full((128,8),bad,dtype=torch.int32),p.repeat(128,1))
            except RuntimeError:
                pass
            else:
                raise RuntimeError("bad ID accepted")
    return dict(duplicate_misses=sum(j[1]["misses"] for j in pair), forced_evictions=8,
                cancellation="before dispatch", wrong_id_rejected=True, duplicate_rejected=True, lease_guard=True)


def bench_routes(store, cpu, gpu, layer):
    rows = []
    for n in (1,128):
        rec = captured(layer,n)
        x, true, p = rec["hc_mixed"],rec["ffn_moe_topk"],rec["ffn_moe_weights_norm"]
        hot = torch.arange(8,dtype=torch.int32).repeat(n,1)
        flat = torch.arange(n*8,dtype=torch.int32).reshape(n,8)
        for kind in ("hot","spread","trace"):
            def ids(i):
                if kind=="hot":
                    return hot
                if kind=="trace":
                    return true
                return (flat+8*i)%256
            reference_out = {}
            for policy, b, budget in (("cpu",cpu,0), ("transfer",gpu,0), ("cache",gpu,BUDGET)):
                with ExpertLayer(store,b,layer,budget) as e:
                    measurements = []
                    for i in range(6):
                        chosen = ids(i)
                        start = perf_counter()
                        out, s = e(x,chosen,p)
                        s["wall_ms"] = (perf_counter()-start)*1e3
                        if policy=="transfer":
                            reference_out[i] = out
                        if policy=="cache":
                            s["drift"] = error(out,reference_out[i],0.0001)["rel"]
                        measurements.append(s)
                    warm = measurements[1:]
                    entry = dict(layer=layer,n=n,kind=kind,policy=policy,slots=e.slots,
                                 stride=e.stride,alloc=e.allocated, unique=len(torch.unique(ids(0))),
                                 median={key:median(m[key] for m in warm) for key in warm[0]},
                                 worst=max(m["wall_ms"] for m in warm),measurements=measurements)
                    rows.append(entry)
                    print("routes", layer,n,kind,policy,round(entry["median"]["wall_ms"],3),flush=True)
    return rows


def full_layer(store, resident, cpu, gpu, layer):
    data = []
    for n in (1,128):
        rec = captured(layer,n)
        x = rec["hc_mixed"].cuda()
        for policy, b, budget in (("cpu",cpu,0),("transfer",gpu,0),("cache",gpu,BUDGET)):
            with ExpertLayer(store,b,layer,budget) as e:
                block = Qwen4MoE(resident,e)
                cold = samples(lambda:block(x),1,0)
                times = samples(lambda:block(x),9 if n==1 else 5)
                y, _ = block(x)
                data.append(dict(n=n,layer=layer,policy=policy,first=cold,hot=times,
                                 final=error(y,rec["ffn_out"])))
    return data


def thread_probe(store,cpu,default):
    rows = []
    rec = captured(0,1)
    args = rec["hc_mixed"],rec["ffn_moe_topk"],rec["ffn_moe_weights_norm"]
    for threads in (1,4,8,12):
        with ExitStack() as stack:
            backend = cpu if threads==8 else stack.enter_context(GroupedBackend(DLL,"cpu",threads))
            e = stack.enter_context(ExpertLayer(store,backend,0))
            for torch_threads in sorted({1,default}):
                torch.set_num_threads(torch_threads)
                y,_ = e(*args)
                error(y,rec["ffn_moe_out"])
                timings = [e(*args)[1]["total_ms"] for _ in range(15)]
                rows.append(dict(ggml=threads,torch=torch_threads,median=median(timings),raw=timings))
    torch.set_num_threads(1)
    return rows


def skeleton(resident,default):
    # HC projections use real Q8_0 matrices. The attention and routed expert outputs
    # are placeholders. These steps are not equivalent to a real decoder.
    residual = torch.randn(1,4,2048,device="cuda")
    zero = torch.zeros(1,2048,device="cuda")

    def mix(h, prefix):
        norm = F.rms_norm(h,(2048,),eps=1e-6).view(1,8192) * resident.dense[prefix+"norm.weight"]
        z = resident.bank.linear(prefix+"down_inject.weight",norm)*0.25
        gate = resident.bank.linear(prefix+"up.weight",F.silu(z[:,:256]).contiguous())
        mixed = (norm*gate.sigmoid()).view(1,4,2048).mean(1)
        return mixed,(2*z[:,256:].sigmoid()).unsqueeze(-1)

    def step(hc, sync, sh):
        h = residual
        for i in range(40):
            prefix = f"blk.{i}."
            if hc:
                x, inject = mix(h,prefix+"hc_attn_")
                h = h + zero[:,None,:]*inject
                x, inject = mix(h,prefix+"hc_ffn_")
            else:
                x = h.mean(1)
            _, ids, p = route(x,resident.dense[prefix+"ffn_gate_inp.weight"])
            common = shared(resident,i,x)[1] if sh else zero
            if sync:
                # Transfer the same payload as static B, with an empty CPU expert.
                host = x.cpu()
                host_ids, host_p = ids.cpu(),p.cpu()
                routed = host.zero_().to(x.device)
            else:
                routed = zero
            update = (common+routed)[:,None,:]
            h = h + (inject*update if hc else update)
        return h

    rows = []
    for nt in sorted({1,default}):
        torch.set_num_threads(nt)
        for hc, sh in ((False,False),(True,False),(True,True)):
            for sync in (False,True):
                t = samples(lambda:step(hc,sync,sh))
                rows.append(dict(torch=nt,hc=hc,sync=sync,shared=sh,**t))
                print("skeleton",nt,hc,sync,sh,t["median_ms"],flush=True)
    torch.set_num_threads(1)
    return rows


def experiments(out,meta,store,resident,cpu,gpu,default):
    meta["stream_tests"] = streams(store,resident,gpu)
    meta["guards"] = boundaries(store,gpu)
    meta["other_iq"] = {}
    for layer in (2,3,8):
        x = torch.randn(1,2048)
        ids = torch.tensor([[0,1,7,127,128,157,231,255]],dtype=torch.int32)
        p = torch.full((1,8),1/8)
        target = fp32(store,layer,x,ids,p)
        meta["other_iq"][layer] = {}
        for dev in (cpu,gpu):
            with ExpertLayer(store,dev,layer,BUDGET) as experts:
                y, _ = experts(x,ids,p)
                meta["other_iq"][layer][str(dev.device)] = dict(types=experts.namespace[-1],
                                                               **error(y,target))
    meta["sequence"] = []
    for layer in (0,1):
        meta["sequence"].extend(replay(store,resident,cpu,gpu,layer))
    meta["threads"] = thread_probe(store,cpu,default)
    meta["routes"],meta["layers"] = [],[]
    for i in (0,1):
        meta["routes"].extend(bench_routes(store,cpu,gpu,i))
        meta["layers"].extend(full_layer(store,resident,cpu,gpu,i))
        (out/"layers.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    meta["skeleton"] = skeleton(resident,default)
    # Warm a known graph, then verify no new bridge plans or storage across repeated calls.
    x = torch.randn(1,2048,device="cuda")
    outbuf = torch.empty(1,512,device="cuda")
    def linear():
        return resident.bank.linear("blk.0.ffn_gate_shexp.weight",x,out=outbuf)
    linear()
    before = gpu.info()
    meta["reuse"] = samples(linear,100)
    check(gpu.info()==before, "hot path created a new plan")
    meta["post"] = memory()


def sequence(layer):
    folder = ROOT/"runs/q3/sequence/trace"
    groups = [{} for _ in range(32)]
    for line in (folder/"tensors.tsv").read_text().splitlines():
        stem, dtype, size, *_ = line.split("\t")
        phase, name = stem.rsplit("-",1)[0].split("-",1)
        if phase=="0" or not name.endswith(f"-{layer}"):
            continue
        key = name.rsplit("-",1)[0]
        if key not in ("hc_mixed","ffn_moe_topk","ffn_out"):
            continue
        data = np.fromfile(folder/(stem+".bin"), dtype="<i4" if dtype=="i32" else "<f4")
        check(data.nbytes==int(size) and len(data)==(8 if key=="ffn_moe_topk" else 2048), "bad step")
        groups[int(phase)-1].setdefault(key,[]).append(torch.from_numpy(data).view(1,-1))
    for g in groups:
        check(len(g["hc_mixed"])==2, "missing step")
    return [(g["hc_mixed"][1].cuda(),g["ffn_moe_topk"][0],g["ffn_out"][0]) for g in groups]


def replay(store,resident,cpu,gpu,layer):
    steps = sequence(layer)
    router = resident.dense[f"blk.{layer}.ffn_gate_inp.weight"]
    check(all(torch.equal(route(x,router)[1].cpu(),ids) for x,ids,_ in steps), "sequence rank mismatch")
    rows = []
    for policy,b,budget in (("cpu",cpu,0),("transfer",gpu,0),("cache",gpu,BUDGET)):
        with ExpertLayer(store,b,layer,budget) as e:
            block = Qwen4MoE(resident,e)
            block(steps[0][0])
            times, stats, errors = [], [], []
            for rep in range(5):
                e.reset()
                torch.cuda.synchronize()
                start = perf_counter()
                outputs = [block(x) for x,_,_ in steps]
                torch.cuda.synchronize()
                times.append((perf_counter()-start)*1000/len(steps))
                stats.append([s for y,s in outputs])
                errors.append(max(error(out[0],target)["rel"] for out,(_,_,target) in zip(outputs,steps)))
            first = stats[0]
            rows.append(dict(layer=layer,policy=policy,median_ms=median(times),max_ms=max(times),
                             hits=sum(s["hits"] for s in first),misses=sum(s["misses"] for s in first),
                             uploaded=sum(s["bytes"] for s in first),raw_ms=times,stats=stats,
                             worst_rel=max(errors)))
            print("sequence",layer,policy,rows[-1]["median_ms"],rows[-1]["hits"],flush=True)
    return rows


def streams(store,resident,gpu):
    names = ["blk.0.ffn_gate_shexp.weight","blk.1.ffn_up_shexp.weight"]
    source = torch.randn(1,2048,device="cuda")
    ref = [resident.bank.linear(name,source) for name in names]
    streams = [torch.cuda.Stream(),torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    saved = []
    for i in range(64):
        with torch.cuda.stream(streams[i%2]):
            saved.append(resident.bank.linear(names[i%2], source.neg().neg()))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    check(all(torch.equal(y,ref[i%2]) for i,y in enumerate(saved)), "cross-stream alias")
    # Exercise the maximum supported workspace and a subsequent small graph.
    large = resident.bank.linear("output.weight",source.expand(128,-1).contiguous())
    check(large.shape==(128,248320) and torch.isfinite(large[0]).all() and
          torch.equal(large[0],large[-1]), "output head")
    del large
    check(torch.equal(resident.bank.linear(names[0], source),ref[0]), "scratch overwrite")
    count = 0
    for name, t in resident.dense.items():
        if t.cpu().view(torch.uint8).numpy().tobytes() != store.rows(name,0,t.shape[0] if t.ndim==2 else 1):
            raise ValueError(f"raw weight changed: {name}")
        count += 1
    return dict(cross_stream=64,dense_bitwise=count,head_rows=128,arena=gpu.info())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--task",choices=("micro","q3","control"),default="q3")
    with torch.inference_mode():
        main(parser.parse_args())
