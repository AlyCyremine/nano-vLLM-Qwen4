"""Freeze deterministic Q1 prompts. No network access or model weights required."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer, __version__ as transformers_version
from nanovllm.config import Config
from nanovllm.qwen4_config import Qwen4Spec

META = ROOT.parent / "models/Qwen4-35B-A3B/hf-metadata"


def freeze(folder, out):
    lock = json.loads((folder / "metadata-lock.json").read_text())
    for name, digest in lock["sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed metadata: {name}")
    raw = json.loads((folder / "config.json").read_text())
    cfg = Config(str(folder), max_model_len=1024, max_num_seqs=1, max_num_batched_tokens=128)
    spec = Qwen4Spec.parse(raw)
    if not (spec == Qwen4Spec.parse(raw["text_config"]) == cfg.qwen4_spec ==
            Qwen4Spec.parse(cfg.text_config)):
        raise ValueError("Raw and HF config disagree")
    gen = json.loads((folder / "generation_config.json").read_text())
    tok = AutoTokenizer.from_pretrained(folder / "tokenizer-compat", trust_remote_code=False,
                                        local_files_only=True)

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    special = {name: encode(name) for name in ("<|endoftext|>", "<|im_start|>", "<|im_end|>",
                                                "<think>", "</think>")}
    stops = gen["eos_token_id"]
    if (stops != [248046, 248044] or special["<|im_end|>"] != [stops[0]]
            or special["<|endoftext|>"] != [stops[1]] or tok.eos_token_id not in stops):
        raise ValueError(f"Unexpected stop tokens {special}, {stops}")
    prompts = {
        "zh": "请用一句中文解释为什么月球会有月相。",
        "code": "Complete the following Python function. Return only Python code.\n"
                "def square(x: int) -> int:\n",
        "math": "只给出数字答案。17 乘以 19 等于多少？",
        "json": '只输出一个 JSON 对象，键为 name 和 count，值分别为字符串 moon 和整数 3。',
        "block": "请记住代号 LUNA-27。\n" + "蓝色 红色 绿色。\n" * 16 + "只输出最开始的代号。",
        "long": "索引 0 的密钥词是雪松。\n" + "".join(
            f"索引 {i} 的词是松树。\n" for i in range(1, 70)) + "只输出索引 0 的密钥词。",
    }
    cases = []
    for name, prompt in prompts.items():
        messages = [{"role": "user", "content": prompt}]
        opts = dict(add_generation_prompt=True, enable_thinking=False)
        rendered = tok.apply_chat_template(messages, tokenize=False, **opts)
        ids = encode(rendered)
        direct = tok.apply_chat_template(messages, tokenize=True, return_dict=False, **opts)
        if ids != direct or tok.decode(ids, skip_special_tokens=False) != rendered:
            raise ValueError(f"{name} chat template or round trip mismatch")
        if not (0 < len(ids) <= 960 and rendered.endswith("<think></think>")):
            raise ValueError(f"{name} invalid length or template {len(ids)}")
        if name == "block" and not 128 < len(ids) < 256:
            raise ValueError(f"Cross-chunk length {len(ids)}")
        if name == "long" and len(ids) < 512:
            raise ValueError(f"Long prefix length {len(ids)}")
        cases.append(dict(name=name, messages=messages, rendered=rendered, ids=ids,
                          positions=list(range(len(ids)))))
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(hf=lock, transformers=transformers_version, spec=asdict(spec),
                    special=special, eos_ids=stops, tokenizer_eos=tok.eos_token_id,
                    enable_thinking=False, max_context=1024, max_new=64, cases=cases)
    with (out / "inputs.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    for case in cases:
        path = out / case["name"]
        with path.with_suffix(".txt").open("xb") as f:
            f.write(case["rendered"].encode())
        with path.with_suffix(".ids").open("x") as f:
            print(*case["ids"], file=f)
        print(case["name"], len(case["ids"]))
    print("HF PASS", lock["revision"], special, stops)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=META)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.metadata, args.out)
