#!/usr/bin/env python3
"""Phase 0 audit script for Qwen/Qwen3.5-2B.

Audits:
1. Runtime environment (Python, PyTorch, CUDA, GPU, Triton, FlashAttention, Transformers)
2. Official config.json (top-level + text_config + layer_types)
3. Safetensors weight inventory (language_model / visual / mtp), including MTP non-zero checks
4. Transformers BF16 Greedy Golden Reference outputs, step-0 top-k logits, VRAM & latency
"""

from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.qwen35_paths import paths

import torch
import transformers
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:  # pragma: no cover
    AutoModelForImageTextToText = None


PROMPTS = [
    {
        "id": "math_short",
        "user": "Please answer with a single number only: what is 17 + 25?",
        "max_new_tokens": 16,
    },
    {
        "id": "python_fib",
        "user": "Write a concise Python function fib(n) that returns the first n Fibonacci numbers as a list.",
        "max_new_tokens": 64,
    },
    {
        "id": "kv_cache_bullets",
        "user": "Explain what KV Cache is in LLM inference in three concise bullet points.",
        "max_new_tokens": 64,
    },
]


def safe_version(module_name: str) -> str:
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", "installed (no __version__)")
    except Exception as exc:
        return f"unavailable ({exc.__class__.__name__}: {exc})"


def audit_environment() -> dict[str, Any]:
    env: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "transformers": transformers.__version__,
        "triton": safe_version("triton"),
        "flash_attn": safe_version("flash_attn"),
        "safetensors": safe_version("safetensors"),
        "huggingface_hub": safe_version("huggingface_hub"),
        "xxhash": safe_version("xxhash"),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        env["gpu"] = {
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_vram_mib": round(total_b / (1024**2), 1),
            "free_vram_mib": round(free_b / (1024**2), 1),
            "multi_processor_count": props.multi_processor_count,
            "bf16_supported": torch.cuda.is_bf16_supported(),
        }
    return env


def audit_config(model_dir: Path) -> dict[str, Any]:
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    hf_cfg = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = raw_cfg.get("text_config", raw_cfg)
    layer_types = text_cfg.get("layer_types", [])
    layer_counts = dict(Counter(layer_types))

    return {
        "hf_config_class": hf_cfg.__class__.__name__,
        "architectures": raw_cfg.get("architectures"),
        "model_type": raw_cfg.get("model_type"),
        "tie_word_embeddings_top": raw_cfg.get("tie_word_embeddings"),
        "has_vision_config": "vision_config" in raw_cfg,
        "text_config": text_cfg,
        "layer_type_counts": layer_counts,
    }


def classify_weight(name: str) -> str:
    if name.startswith("model.visual.") or name.startswith("visual."):
        return "visual"
    if name.startswith("mtp."):
        return "mtp"
    if name.startswith("model.language_model.") or name.startswith("lm_head.") or name.startswith("model."):
        return "language_model"
    return "other"


def audit_weights(model_dir: Path) -> dict[str, Any]:
    safetensor_files = sorted(model_dir.glob("*.safetensors"))
    assert safetensor_files, f"No .safetensors files found in {model_dir}"

    summary = defaultdict(lambda: {"tensors": 0, "params": 0, "bytes": 0, "dtypes": Counter()})
    mtp_tensors: list[dict[str, Any]] = []
    layer0_keys: list[dict[str, Any]] = []
    layer3_keys: list[dict[str, Any]] = []
    non_layer_lm_keys: list[dict[str, Any]] = []
    other_keys: list[str] = []

    for sf in safetensor_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for key in sorted(f.keys()):
                slice_obj = f.get_slice(key)
                shape = list(slice_obj.get_shape())
                dtype_str = str(slice_obj.get_dtype())
                num_params = 1
                for d in shape:
                    num_params *= d

                tensor = f.get_tensor(key)
                nbytes = tensor.numel() * tensor.element_size()

                cat = classify_weight(key)
                summary[cat]["tensors"] += 1
                summary[cat]["params"] += num_params
                summary[cat]["bytes"] += nbytes
                summary[cat]["dtypes"][str(tensor.dtype)] += 1

                if cat == "mtp":
                    t_f32 = tensor.float()
                    mtp_tensors.append(
                        {
                            "name": key,
                            "shape": shape,
                            "dtype": str(tensor.dtype),
                            "nbytes": nbytes,
                            "abs_max": float(t_f32.abs().max().item()),
                            "mean": float(t_f32.mean().item()),
                            "std": float(t_f32.std().item()) if t_f32.numel() > 1 else 0.0,
                            "all_zero": bool(torch.all(tensor == 0).item()),
                        }
                    )
                elif cat == "language_model":
                    if ".layers.0." in key:
                        layer0_keys.append({"name": key, "shape": shape, "dtype": str(tensor.dtype)})
                    elif ".layers.3." in key:
                        layer3_keys.append({"name": key, "shape": shape, "dtype": str(tensor.dtype)})
                    elif ".layers." not in key:
                        non_layer_lm_keys.append({"name": key, "shape": shape, "dtype": str(tensor.dtype)})
                elif cat == "other":
                    other_keys.append(key)

    formatted_summary = {}
    for cat, stats in summary.items():
        formatted_summary[cat] = {
            "tensors": stats["tensors"],
            "params": stats["params"],
            "params_m": round(stats["params"] / 1e6, 2),
            "gib": round(stats["bytes"] / (1024**3), 4),
            "mib": round(stats["bytes"] / (1024**2), 2),
            "dtypes": dict(stats["dtypes"]),
        }

    return {
        "safetensor_files": [p.name for p in safetensor_files],
        "category_summary": formatted_summary,
        "mtp_tensors": mtp_tensors,
        "sample_layer0_linear_attn": layer0_keys,
        "sample_layer3_full_attn": layer3_keys,
        "non_layer_lm_keys": non_layer_lm_keys,
        "other_keys": other_keys,
    }


def load_hf_reference_model(model_dir: Path):
    """Load official Qwen3.5-2B in BF16 on CUDA for Golden Reference generation."""
    load_errors: list[str] = []

    # Prefer AutoModelForImageTextToText first since the official checkpoint
    # top-level architecture is Qwen3_5ForConditionalGeneration (model.language_model.*).
    candidates = []
    if AutoModelForImageTextToText is not None:
        candidates.append(("AutoModelForImageTextToText", AutoModelForImageTextToText))
    candidates.append(("AutoModelForCausalLM", AutoModelForCausalLM))

    for label, cls in candidates:
        try:
            t0 = time.perf_counter()
            model, loading_info = cls.from_pretrained(
                str(model_dir),
                dtype=torch.bfloat16,
                output_loading_info=True,
            )
            model = model.to("cuda")
            model.eval()
            elapsed = time.perf_counter() - t0
            return model, label, elapsed, loading_info
        except Exception as exc:
            load_errors.append(f"{label}: {exc.__class__.__name__}: {exc}")

    raise RuntimeError("Failed to load reference model:\n" + "\n".join(load_errors))


@torch.inference_mode()
def run_golden_reference(model_dir: Path) -> dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model, loader_class, load_sec, loading_info = load_hf_reference_model(model_dir)
    torch.cuda.synchronize()
    vram_after_load_mib = torch.cuda.memory_allocated() / (1024**2)

    # Warmup short forward pass
    warm_ids = torch.tensor([[tokenizer.eos_token_id or 0]], device="cuda", dtype=torch.long)
    _ = model(input_ids=warm_ids)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    cases: list[dict[str, Any]] = []
    for spec in PROMPTS:
        messages = [{"role": "user", "content": spec["user"]}]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        input_ids = torch.tensor([prompt_ids], device="cuda", dtype=torch.long)

        # 1. Step-0 Prefill logits (exact Golden Reference for Phase 1 numerical alignment)
        torch.cuda.synchronize()
        t_pre0 = time.perf_counter()
        out = model(input_ids=input_ids, use_cache=True)
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        last_logits = out.logits[0, -1].float()
        top_vals, top_idx = torch.topk(last_logits, k=10)
        step0_top10 = [
            {
                "token_id": int(tid),
                "token_str": tokenizer.decode([int(tid)]),
                "logit": round(float(val), 6),
            }
            for tid, val in zip(top_idx.tolist(), top_vals.tolist())
        ]

        # 2. Full Greedy generation
        torch.cuda.synchronize()
        t_gen0 = time.perf_counter()
        gen_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=spec["max_new_tokens"],
            do_sample=False,
            use_cache=True,
        )
        torch.cuda.synchronize()
        total_gen_sec = time.perf_counter() - t_gen0

        completion_ids = gen_ids[0, len(prompt_ids) :].tolist()
        completion_text = tokenizer.decode(completion_ids, skip_special_tokens=False)
        decode_sec = max(total_gen_sec - prefill_ms / 1000.0, 1e-6)
        decode_tok_s = max(len(completion_ids) - 1, 1) / decode_sec

        cases.append(
            {
                "id": spec["id"],
                "user": spec["user"],
                "max_new_tokens": spec["max_new_tokens"],
                "prompt_text": prompt_text,
                "prompt_token_ids": prompt_ids,
                "num_prompt_tokens": len(prompt_ids),
                "step0_top10": step0_top10,
                "completion_token_ids": completion_ids,
                "num_completion_tokens": len(completion_ids),
                "completion_text": completion_text,
                "prefill_ms": round(prefill_ms, 2),
                "total_gen_ms": round(total_gen_sec * 1000.0, 2),
                "approx_decode_tok_s": round(decode_tok_s, 2),
            }
        )

    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024**2)
    peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024**2)

    return {
        "loader_class": loader_class,
        "load_time_sec": round(load_sec, 2),
        "loading_info": {
            "missing_keys": list(loading_info.get("missing_keys", [])),
            "unexpected_keys": list(loading_info.get("unexpected_keys", [])),
            "mismatched_keys": [str(x) for x in loading_info.get("mismatched_keys", [])],
        },
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "vram_after_load_mib": round(vram_after_load_mib, 1),
        "peak_allocated_vram_mib": round(peak_vram_mib, 1),
        "peak_reserved_vram_mib": round(peak_reserved_mib, 1),
        "cases": cases,
    }


def main() -> int:
    args = paths(report="qwen3_5_2b_greedy_baseline.json", baseline=False)
    model_dir, out_path = args.model_dir, args.report

    print(f"[audit] Model dir: {model_dir}", flush=True)
    meta_path = model_dir / "download_meta.json"
    download_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    env = audit_environment()
    print("[audit] Environment checked.", flush=True)

    cfg = audit_config(model_dir)
    print(f"[audit] Config checked: model_type={cfg['model_type']}, layers={cfg['layer_type_counts']}", flush=True)

    weights = audit_weights(model_dir)
    print(f"[audit] Weights checked: {weights['category_summary']}", flush=True)
    print(f"[audit] MTP tensors found: {len(weights['mtp_tensors'])}", flush=True)

    golden = run_golden_reference(model_dir)
    print(
        f"[audit] Golden reference done via {golden['loader_class']}: "
        f"load={golden['vram_after_load_mib']} MiB, peak={golden['peak_allocated_vram_mib']} MiB",
        flush=True,
    )

    report = {
        "model_dir": str(model_dir),
        "download_meta": {
            "repo_id": download_meta.get("repo_id", "Qwen/Qwen3.5-2B"),
            "revision": download_meta.get("revision", "unknown"),
            "endpoint": download_meta.get("endpoint", "unknown"),
        },
        "environment": env,
        "config_audit": cfg,
        "weights_audit": weights,
        "golden_reference": golden,
    }
    with out_path.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)
    print(f"[audit] Saved full report & golden baseline to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
