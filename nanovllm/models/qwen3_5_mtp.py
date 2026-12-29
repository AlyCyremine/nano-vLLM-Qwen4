import torch
from torch import nn

from nanovllm.layers.layernorm import ZeroCenteredRMSNorm
from nanovllm.layers.linear import ReplicatedLinear
from nanovllm.models.qwen3_5 import Qwen3_5Attention, Qwen3_5MLP


class Qwen3_5MTPDecoderLayer(nn.Module):
    """Single full-attention decoder layer inside Qwen3.5 native MTP head."""

    def __init__(self, config) -> None:
        super().__init__()
        self.self_attn = Qwen3_5Attention(config)
        self.mlp = Qwen3_5MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = ZeroCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3_5MTP(nn.Module):
    """Qwen3.5 native Multi-Token Prediction (MTP) draft module.

    Loads the 15 official `mtp.*` tensors and shares `embed_tokens` & `lm_head`
    with the target `Qwen3_5ForCausalLM` backbone (zero extra embedding VRAM).
    """

    def __init__(self, config) -> None:
        super().__init__()
        text_config = getattr(config, "text_config", config)
        self.config = text_config
        self.num_mtp_layers = getattr(text_config, "mtp_num_hidden_layers", 1)
        assert self.num_mtp_layers >= 1

        self.pre_fc_norm_embedding = ZeroCenteredRMSNorm(text_config.hidden_size, eps=text_config.rms_norm_eps)
        self.pre_fc_norm_hidden = ZeroCenteredRMSNorm(text_config.hidden_size, eps=text_config.rms_norm_eps)
        self.fc = ReplicatedLinear(text_config.hidden_size * 2, text_config.hidden_size, bias=False)
        self.layers = nn.ModuleList([Qwen3_5MTPDecoderLayer(text_config) for _ in range(self.num_mtp_layers)])
        self.norm = ZeroCenteredRMSNorm(text_config.hidden_size, eps=text_config.rms_norm_eps)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        emb_norm = self.pre_fc_norm_embedding(inputs_embeds)
        hid_norm = self.pre_fc_norm_hidden(previous_hidden_states)
        hidden_states = self.fc(torch.cat([emb_norm, hid_norm], dim=-1))

        layer = self.layers[layer_idx % self.num_mtp_layers]
        hidden_states, residual = layer(positions, hidden_states, None)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states
