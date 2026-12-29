"""Strict metadata adapter for the Qwen4-35B-A3B text backbone."""
from dataclasses import dataclass
from collections.abc import Mapping
from typing import ClassVar


def _get(obj, key):
    return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)


@dataclass(frozen=True, slots=True)
class Qwen4Spec:
    output_gate_type: ClassVar[str] = "sigmoid"
    ple_eos_token_id: ClassVar[int] = 248044
    layers: tuple[str, ...]
    num_experts: int
    top_k: int
    shared_width: int
    ple_layers: tuple[int, ...]  # HF uses one-based layer IDs

    @property
    def ple_indices(self) -> tuple[int, ...]:
        """Zero-based indices for GGUF and the runner."""
        return tuple(layer_id - 1 for layer_id in self.ple_layers)

    @classmethod
    def parse(cls, config):
        root = _get(config, "model_type")
        text = _get(config, "text_config") if root == "qwen4_moe" else config
        if root not in ("qwen4_moe", "qwen4_moe_text") or _get(text, "model_type") != "qwen4_moe_text":
            raise ValueError(f"Invalid Qwen4 model_type: {root!r}, text_config.model_type={_get(text, 'model_type')!r}")
        for key, expected in (
            ("num_hidden_layers", 40), ("hidden_size", 2048), ("num_experts", 256),
            ("num_experts_per_tok", 8), ("moe_intermediate_size", 512),
            ("shared_expert_intermediate_size", 512), ("ple_layer_ids", [2]),
            ("vocab_size", 248320), ("full_attention_interval", 4),
            ("output_gate_type", cls.output_gate_type), ("eos_token_id", cls.ple_eos_token_id),
        ):
            value = _get(text, key)
            if value != expected:
                raise ValueError(f"{key}: expected {expected!r}, got {value!r}")
        layers = _get(text, "layer_types")
        if not isinstance(layers, (list, tuple)) or len(layers) != 40:
            raise ValueError("layer_types must contain 40 layers")
        kinds = {"linear_attention": "GDN", "full_attention": "QSA", "indexed_attention": "QSA"}
        normalized = []
        for i, name in enumerate(layers):
            expected = "QSA" if i % 4 == 3 else "GDN"
            if not isinstance(name, str) or kinds.get(name) != expected:
                raise ValueError(f"layer_types[{i}]: expected {expected}, got {name!r}")
            normalized.append(expected)
        return cls(tuple(normalized), _get(text, "num_experts"), _get(text, "num_experts_per_tok"),
                   _get(text, "shared_expert_intermediate_size"), tuple(_get(text, "ple_layer_ids")))
