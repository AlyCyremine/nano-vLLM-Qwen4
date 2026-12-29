"""Offline Q0 smoke test: actual Qwen4 metadata, CUDA, FlashAttention, Triton and nvcc."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version

import torch
from flash_attn import flash_attn_func
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nanovllm.layers.attention import store_kvcache


def check_metadata(folder):
    lock = json.loads((folder / "metadata-lock.json").read_text())
    for name, expected in lock["sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Metadata differs from lock: {name}")
    cfg = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    text = cfg.text_config
    assert cfg.model_type == "qwen4_moe" and text.model_type == "qwen4_moe_text"
    assert text.layer_types == (["linear_attention"] * 3 + ["indexed_attention"]) * 10
    assert (text.num_experts, text.num_experts_per_tok) == (256, 8)
    tokenizer = AutoTokenizer.from_pretrained(folder / "tokenizer-compat", local_files_only=True,
                                              trust_remote_code=False)
    message = "你好，Qwen4！\nprint(17 * 19)"
    ids = tokenizer.encode(message, add_special_tokens=False)
    assert tokenizer.decode(ids) == message
    rendered = tokenizer.apply_chat_template([{"role":"user", "content": message}],
                                              tokenize=False, add_generation_prompt=True)
    assert message in rendered
    print("metadata PASS", lock["revision"], cfg.model_type, text.model_type,
          "30 GDN / 10 QSA", type(tokenizer).__name__, "tokens", len(ids),
          "chat tokens", len(tokenizer.encode(rendered, add_special_tokens=False)))


def check_cuda():
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    print(subprocess.check_output([nvcc, "--version"], text=True).splitlines()[-2])
    print(subprocess.check_output(["c++", "--version"], text=True).splitlines()[0])
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.version.cuda)
    major, minor = torch.cuda.get_device_capability()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "check.cu"
        src.write_text('__global__ void add_one(float* p) { p[0] += 1.0f; }')
        subprocess.run([nvcc, f"-arch=sm_{major}{minor}", "-c", str(src),
                        "-o", str(src.with_suffix(".o"))], check=True)
    torch.manual_seed(42)
    q = torch.randn(1, 16, 4, 128, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    out = flash_attn_func(q, k, v, causal=True)
    qf, kf, vf = (x.float().transpose(1, 2) for x in (q, k, v))
    scores = (qf @ kf.transpose(-1, -2)) / 128**0.5
    scores.masked_fill_(torch.ones(16, 16, device="cuda", dtype=torch.bool).triu(1), -torch.inf)
    ref = (scores.softmax(-1) @ vf).transpose(1, 2)
    torch.testing.assert_close(out.float(), ref, atol=0.02, rtol=0.02)
    kc, vc = torch.zeros_like(k), torch.zeros_like(v)
    slots = torch.arange(15, -1, -1, device="cuda", dtype=torch.int32)
    store_kvcache(k[0], v[0], kc, vc, slots)
    assert torch.equal(kc, k.flip(1)) and torch.equal(vc, v.flip(1))
    print("nvcc / FlashAttention / Triton KV PASS, max_abs", (out.float()-ref).abs().max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=ROOT.parent / "models/Qwen4-35B-A3B/hf-metadata")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    print(sys.executable, sys.version.split()[0])
    for package in ("torch", "transformers", "huggingface-hub", "kernels", "triton", "flash-attn"):
        print(package, version(package))
    check_metadata(args.metadata)
    if not args.metadata_only:
        check_cuda()
