import json
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Any
import torch
from transformers import AutoConfig
from nanovllm.qwen4_config import Qwen4Spec


_DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def _resolve_torch_dtype(cfg: Any) -> torch.dtype:
    raw = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)
    if isinstance(raw, torch.dtype):
        return raw
    if isinstance(raw, str) and raw.lower() in _DTYPE_MAP:
        return _DTYPE_MAP[raw.lower()]
    return torch.bfloat16


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384  # 一次 batch 最多调度多少 token
    max_num_seqs: int = 512  # 一次 batch 最多调度多少 sequence
    max_model_len: int = 4096  # 模型最大长度（prompt tokens + completion tokens）
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1  # 默认不进行多 GPU Tensor Parallel
    enforce_eager: bool = False  # 是否关闭 CUDA Graph
    hf_config: Any = None  # 顶层 HF AutoConfig
    text_config: Any = None  # 纯文本子配置（非多模态模型时等于 hf_config）
    model_dtype: torch.dtype = torch.bfloat16
    is_hybrid_model: bool = False
    num_full_attention_layers: int = 0
    num_linear_attention_layers: int = 0
    enable_prefix_caching: bool | None = None
    max_num_state_slots: int = -1
    enable_mtp: bool = False
    num_speculative_tokens: int = 0
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    qwen4_spec: Qwen4Spec | None = None
    stop_token_ids: frozenset[int] = frozenset()

    def __post_init__(self):
        assert os.path.isdir(self.model), f"Model directory not found: {self.model}"
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8

        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.text_config = getattr(self.hf_config, "text_config", self.hf_config)
        self.model_dtype = _resolve_torch_dtype(self.text_config)
        self.max_model_len = min(self.max_model_len, self.text_config.max_position_embeddings)

        layer_types = getattr(self.text_config, "layer_types", None)
        self.qwen4_spec = None
        if self.hf_config.model_type in ("qwen4_moe", "qwen4_moe_text"):
            self.qwen4_spec = Qwen4Spec.parse(self.hf_config)
            generation = json.loads((Path(self.model) / "generation_config.json").read_text(encoding="utf-8"))
            stops = generation.get("eos_token_id")
            if not isinstance(stops, list) or sorted(stops) != [248044, 248046]:
                raise ValueError(f"Unexpected generation eos_token_id: {stops!r}")
            self.stop_token_ids = frozenset(stops)
            self.is_hybrid_model = True
            self.num_linear_attention_layers = self.qwen4_spec.layers.count("GDN")
            self.num_full_attention_layers = self.qwen4_spec.layers.count("QSA")
            if self.enable_mtp:
                raise ValueError("Qwen4 Q1 supports metadata only, without MTP.")
        elif layer_types and "linear_attention" in layer_types:
            self.is_hybrid_model = True
            self.num_linear_attention_layers = sum(1 for t in layer_types if t == "linear_attention")
            self.num_full_attention_layers = sum(1 for t in layer_types if t == "full_attention")
            assert self.num_linear_attention_layers + self.num_full_attention_layers == self.text_config.num_hidden_layers
        else:
            self.is_hybrid_model = False
            self.num_full_attention_layers = self.text_config.num_hidden_layers
            self.num_linear_attention_layers = 0

        if self.is_hybrid_model:
            if self.tensor_parallel_size != 1:
                raise ValueError("Hybrid models currently support tensor_parallel_size=1 only.")
            if self.enable_prefix_caching is True:
                raise ValueError("Prefix caching is not yet supported for hybrid linear-attention models.")
            self.enable_prefix_caching = False
            # Hybrid CUDA Graph capture is planned for Phase 3; force eager for now.
            self.enforce_eager = True
            if self.enable_mtp:
                mtp_layers = getattr(self.text_config, "mtp_num_hidden_layers", 0)
                if mtp_layers < 1:
                    raise ValueError("Model config does not declare native MTP layers (mtp_num_hidden_layers < 1).")
                if self.num_speculative_tokens <= 0:
                    self.num_speculative_tokens = 2
                if self.max_num_state_slots <= 0:
                    # Keep active + (K+1) verify intermediate state pools safe on 8 GB GPUs.
                    default_slots = 8 if self.num_speculative_tokens <= 3 else 4
                    self.max_num_state_slots = min(self.max_num_seqs, default_slots)
            else:
                self.num_speculative_tokens = 0
                if self.max_num_state_slots <= 0:
                    # Cap default state pool slots to stay safe on 8 GB GPUs (18.65 MiB/slot).
                    self.max_num_state_slots = min(self.max_num_seqs, 16)
            self.max_num_seqs = min(self.max_num_seqs, self.max_num_state_slots)
            self.max_num_batched_tokens = min(self.max_num_batched_tokens, max(self.max_model_len, 4096))
        else:
            if self.enable_mtp:
                raise ValueError("Native MTP speculative decoding is currently supported for Qwen3.5 hybrid models.")
            self.num_speculative_tokens = 0
            if self.enable_prefix_caching is None:
                self.enable_prefix_caching = True
