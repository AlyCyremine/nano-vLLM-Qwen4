from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from torch import nn

from nanovllm.models.qwen4_moe import Qwen4TextModel

if TYPE_CHECKING:
    from nanovllm.config import Config


class _ModelRegistry(Mapping):
    """Resolve legacy GPU runners only when requested by the caller."""
    _names = ("qwen3", "qwen3_5", "qwen3_5_text", "qwen4_moe", "qwen4_moe_text")

    def __iter__(self):
        return iter(self._names)

    def __len__(self):
        return len(self._names)

    def __contains__(self, name):
        return name in self._names

    def __getitem__(self, name):
        if name in ("qwen4_moe", "qwen4_moe_text"):
            return Qwen4TextModel
        if name == "qwen3":
            from nanovllm.models.qwen3 import Qwen3ForCausalLM
            return Qwen3ForCausalLM
        if name in ("qwen3_5", "qwen3_5_text"):
            from nanovllm.models.qwen3_5 import Qwen3_5ForCausalLM
            return Qwen3_5ForCausalLM
        raise KeyError(name)


MODEL_REGISTRY: Mapping[str, type[nn.Module]] = _ModelRegistry()


def build_model(config: Config) -> nn.Module:
    model_type = getattr(config.text_config, "model_type", None) or getattr(config.hf_config, "model_type", None)
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model_type: {model_type!r}. Supported: {sorted(MODEL_REGISTRY)}")
    model_cls = MODEL_REGISTRY[model_type]
    if model_cls is Qwen4TextModel:
        raise NotImplementedError("Use Qwen4TextModel.from_resident(store, resident, cpu_backend, spec)")
    if model_type in ("qwen3_5", "qwen3_5_text"):
        return model_cls(config.text_config, enable_mtp=config.enable_mtp)
    return model_cls(config.text_config)
