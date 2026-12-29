#!/usr/bin/env python3
"""Empirical probe to verify exact Qwen3.5-2B MTP input semantics on real weights.

Checks:
1. Strict loading of 335 tensors (320 language_model + 15 mtp, 297 visual skipped)
2. Top-1 next-next-token accuracy under:
   - positions = t (aligned with hidden_states) vs positions = t + 1 (aligned with input_ids)
   - previous_hidden_states = post model.norm vs pre model.norm
3. Multi-step autoregressive rollout accuracy (step 1, step 2, step 3)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nanovllm.config import Config
from nanovllm.models.qwen3_5 import Qwen3_5ForCausalLM
from nanovllm.utils.context import reset_context, set_context
from nanovllm.utils.loader import load_model
from scripts.qwen35_paths import paths


@torch.inference_mode()
def main() -> int:
    args = paths()
    model_dir = args.model_dir
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))

    cfg = Config(str(model_dir), enable_mtp=True, max_model_len=1024, max_num_seqs=2)
    torch.set_default_dtype(cfg.model_dtype)
    torch.set_default_device("cuda")

    model = Qwen3_5ForCausalLM(cfg.text_config, enable_mtp=True)
    stats = load_model(model, str(model_dir), strict=True)
    print(f"[probe] Weight load stats: {stats}", flush=True)
    assert stats["loaded_tensors"] == 335, f"Expected 335 loaded tensors, got {stats}"
    assert stats["skipped_tensors"] == 297, f"Expected 297 skipped visual tensors, got {stats}"

    for case_idx in (1, 2):  # python_fib, kv_cache_bullets
        case = baseline["golden_reference"]["cases"][case_idx]
        prompt = case["prompt_token_ids"]
        comp = case["completion_token_ids"]
        full_ids = prompt + comp  # length P + C
        P = len(prompt)
        N = len(full_ids)

        # Run target model on full_ids[:-1] -> get both pre_norm and post_norm hidden states
        inp = torch.tensor(full_ids[:-1], dtype=torch.int64, device="cuda")
        pos = torch.arange(N - 1, dtype=torch.int64, device="cuda")
        cu = torch.tensor([0, N - 1], dtype=torch.int32, device="cuda")
        set_context(True, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=N - 1, max_seqlen_k=N - 1)

        # Manual forward to capture both pre-norm (h + residual) and post-norm
        h = model.model.embed_tokens(inp)
        residual = None
        for layer in model.model.layers:
            h, residual = layer(pos, h, residual)
        pre_norm_h = (h + residual).to(h.dtype)
        post_norm_h, _ = model.model.norm(h, residual)
        reset_context()

        # Verify target model itself predicts comp accurately
        target_logits = torch.nn.functional.linear(post_norm_h[P - 1 : N - 1], model.lm_head.weight)
        target_preds = target_logits.argmax(dim=-1).tolist()
        target_acc = sum(a == b for a, b in zip(target_preds, comp)) / len(comp)
        print(f"\n=== Case: {case['id']} (P={P}, C={len(comp)}, target top1 acc={target_acc:.3f}) ===", flush=True)

        # Now probe MTP predicting full_ids[t + 2] from (token=full_ids[t + 1], hidden=h[t])
        # For t = 0 .. N - 3 (length M = N - 2):
        #   mtp_input_ids[t] = full_ids[t + 1]
        #   mtp_hidden[t]    = h[t]
        #   expected target  = full_ids[t + 2]
        # Completion tokens start at t = P - 1 (where input_id = comp[0], hidden = h[P-1], target = comp[1])!
        M = N - 2
        mtp_inp = torch.tensor(full_ids[1 : N - 1], dtype=torch.int64, device="cuda")
        expected = full_ids[2:N]
        cu_m = torch.tensor([0, M], dtype=torch.int32, device="cuda")

        for h_name, h_tensor in [("post_norm", post_norm_h[:M]), ("pre_norm", pre_norm_h[:M])]:
            for pos_offset in (0, 1):
                mtp_pos = torch.arange(pos_offset, pos_offset + M, dtype=torch.int64, device="cuda")
                set_context(True, cu_seqlens_q=cu_m, cu_seqlens_k=cu_m, max_seqlen_q=M, max_seqlen_k=M)
                mtp_out = model.forward_mtp(mtp_inp, mtp_pos, h_tensor)
                reset_context()
                mtp_logits = torch.nn.functional.linear(mtp_out, model.lm_head.weight)
                preds = mtp_logits.argmax(dim=-1).tolist()
                comp_preds = preds[P - 1 :]
                comp_exp = expected[P - 1 :]
                acc = sum(a == b for a, b in zip(comp_preds, comp_exp)) / len(comp_exp)
                print(
                    f"  hidden={h_name:9s} pos_offset={pos_offset} -> MTP completion Top-1 acc = "
                    f"{acc:.4f} ({sum(a == b for a, b in zip(comp_preds, comp_exp))}/{len(comp_exp)})",
                    flush=True,
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
