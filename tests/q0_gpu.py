"""Real Qwen3.5-2B boundary, cancellation and mixed-budget GPU checks."""
import gc
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm import LLM, SamplingParams
from scripts.qwen35_paths import paths


def check_free(engine):
    sc = engine.scheduler
    assert sc.is_finished() and sc.state_manager.num_used_slots == 0
    assert len(sc.block_manager.free_block_ids) == len(sc.block_manager.blocks)
    assert not sc.block_manager.used_block_ids


def run(engine):
    def params(n):
        return SamplingParams(temperature=0., max_tokens=n, ignore_eos=True)

    for length in (0, 1024, 1025):
        try:
            engine.add_request([42] * length, params(4))
        except ValueError:
            check_free(engine)
        else:
            raise AssertionError(f"Unexpected admission at {length}")
    for steps in (0, 1, 3):
        key = engine.add_request([42] * 300, params(8))
        for _ in range(steps):
            engine.step()
        assert engine.cancel_request(key)
        check_free(engine)

    near = engine.generate([[42]*1023, [42]*1022], params(8), use_tqdm=False)
    lengths = [len(x["token_ids"]) for x in near]
    assert lengths == [1, 2], lengths
    check_free(engine)

    prompt = engine.tokenizer.encode("Compute 1 + 2. Give just the result.")
    mixed = engine.generate([prompt, prompt], [params(2), params(12)], use_tqdm=False)
    check_free(engine)
    solo = engine.generate([prompt], params(12), use_tqdm=False)[0]
    check_free(engine)
    assert [len(x["token_ids"]) for x in mixed] == [2,12]
    assert mixed[1]["token_ids"] == solo["token_ids"], (mixed, solo)
    return {"near_limit": lengths, "mixed_lengths": [2,12], "long_equals_solo": True,
            "cancel_steps": [0,1,3], "leak_checks": "PASS"}


if __name__ == "__main__":
    args = paths(report="q0-gpu.json", baseline=False, gpu_budget=True)
    report = {}
    for mtp in (False, True):
        engine = LLM(str(args.model_dir), enable_mtp=mtp, num_speculative_tokens=2 if mtp else 0,
                     max_model_len=1024, max_num_seqs=2, max_num_batched_tokens=128,
                     gpu_memory_utilization=args.gpu_memory_utilization or 0.82)
        try:
            label = "mtp" if mtp else "standard"
            report[label] = run(engine)
            print(label, report[label], flush=True)
        finally:
            engine.exit()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
