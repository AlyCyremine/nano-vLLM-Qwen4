from torch import nn

from nanovllm.config import Config
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.qwen3_5 import Qwen3_5ForCausalLM


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "qwen3": Qwen3ForCausalLM,
    "qwen3_5": Qwen3_5ForCausalLM,
    "qwen3_5_text": Qwen3_5ForCausalLM,
}


def build_model(config: Config) -> nn.Module:
    model_type = getattr(config.text_config, "model_type", None) or getattr(config.hf_config, "model_type", None)
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model_type: {model_type!r}. Supported: {sorted(MODEL_REGISTRY)}")
    model_cls = MODEL_REGISTRY[model_type]
    if model_cls is Qwen3_5ForCausalLM:
        return model_cls(config.text_config, enable_mtp=config.enable_mtp)
    return model_cls(config.text_config)
