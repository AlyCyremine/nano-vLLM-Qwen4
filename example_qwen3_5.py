#!/usr/bin/env python3
"""Minimal Qwen3.5-2B pure-text inference example using nano-vLLM."""

from scripts.qwen35_paths import paths
from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams


def main():
    model_path = str(paths(baseline=False).model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    llm = LLM(
        model_path,
        enforce_eager=True,
        tensor_parallel_size=1,
        max_model_len=2048,
        max_num_seqs=4,
        gpu_memory_utilization=0.80,
    )
    try:
        sampling_params = SamplingParams(temperature=0.0, max_tokens=128)
        raw_prompts = [
            "Please answer with a single number only: what is 17 + 25?",
            "Write a concise Python function fib(n) that returns the first n Fibonacci numbers as a list.",
        ]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for p in raw_prompts
        ]
        outputs = llm.generate(prompts, sampling_params)
        for raw_p, out in zip(raw_prompts, outputs):
            print(f"\nUser: {raw_p}")
            print(f"Assistant ({len(out['token_ids'])} tokens):\n{out['text']}")
    finally:
        llm.exit()


if __name__ == "__main__":
    main()
