import torch
from torch import nn
import torch.distributed as dist

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.gated_delta_net import GatedDeltaNet
from nanovllm.layers.layernorm import ZeroCenteredRMSNorm
from nanovllm.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope


class Qwen3_5Attention(nn.Module):
    """Qwen3.5 Gated Full Attention with Zero-Centered Q/K RMSNorm and Partial RoPE."""

    def __init__(self, config) -> None:
        super().__init__()
        tp_size = dist.get_world_size() if dist.is_initialized() else 1
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size

        self.head_dim = getattr(config, "head_dim", None) or (config.hidden_size // self.total_num_heads)
        self.attn_output_gate = getattr(config, "attn_output_gate", True)
        self.q_size = self.num_heads * self.head_dim
        self.q_proj_size = self.q_size * (2 if self.attn_output_gate else 1)
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5

        attention_bias = getattr(config, "attention_bias", False)
        total_q_proj_size = self.total_num_heads * self.head_dim * (2 if self.attn_output_gate else 1)
        total_kv_size = self.total_num_kv_heads * self.head_dim

        self.qkv_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [total_q_proj_size, total_kv_size, total_kv_size],
            bias=attention_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=attention_bias,
        )
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        rope_params = getattr(config, "rope_parameters", None) or {}
        rope_theta = rope_params.get("rope_theta", getattr(config, "rope_theta", 10000000.0))
        partial_rotary_factor = rope_params.get(
            "partial_rotary_factor", getattr(config, "partial_rotary_factor", 0.25)
        )
        rotary_dim = int(self.head_dim * partial_rotary_factor)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=rotary_dim,
            max_position=config.max_position_embeddings,
            base=rope_theta,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q_raw, k, v = qkv.split([self.q_proj_size, self.kv_size, self.kv_size], dim=-1)

        if self.attn_output_gate:
            # Official Qwen3.5 layout: q_proj outputs [num_heads, 2 * head_dim] interleaved per head.
            q, gate = q_raw.view(-1, self.num_heads, self.head_dim * 2).chunk(2, dim=-1)
            q = q.contiguous()
            gate = gate.reshape(-1, self.q_size)
        else:
            q = q_raw.view(-1, self.num_heads, self.head_dim)
            gate = None

        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)

        o = self.attn(q, k, v)
        o = o.reshape(-1, self.q_size)
        if gate is not None:
            o = o * torch.sigmoid(gate)
        return self.o_proj(o)


class Qwen3_5MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class Qwen3_5DecoderLayer(nn.Module):

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(
                hidden_size=config.hidden_size,
                num_k_heads=config.linear_num_key_heads,
                num_v_heads=config.linear_num_value_heads,
                head_k_dim=config.linear_key_head_dim,
                head_v_dim=config.linear_value_head_dim,
                conv_kernel_size=config.linear_conv_kernel_dim,
                rms_norm_eps=config.rms_norm_eps,
            )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config)
        else:
            raise ValueError(f"Unsupported layer_type at layer {layer_idx}: {self.layer_type}")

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

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3_5Model(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3_5DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = ZeroCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3_5ForCausalLM(nn.Module):
    weight_prefix_mapping = {
        "model.language_model.": "model.",
    }
    ignored_weight_prefixes = (
        "model.visual.",
        "mtp.",
    )
    packed_modules_mapping = {
        ".q_proj": (".qkv_proj", 0),
        ".k_proj": (".qkv_proj", 1),
        ".v_proj": (".qkv_proj", 2),
        ".gate_proj": (".gate_up_proj", 0),
        ".up_proj": (".gate_up_proj", 1),
    }

    def __init__(self, config, enable_mtp: bool = False) -> None:
        super().__init__()
        text_config = getattr(config, "text_config", config)
        self.config = text_config
        self.enable_mtp = enable_mtp
        self.model = Qwen3_5Model(text_config)
        self.lm_head = ParallelLMHead(text_config.vocab_size, text_config.hidden_size)
        if getattr(text_config, "tie_word_embeddings", True):
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

        if enable_mtp:
            from nanovllm.models.qwen3_5_mtp import Qwen3_5MTP
            self.mtp = Qwen3_5MTP(text_config)
            self.ignored_weight_prefixes = ("model.visual.",)
        else:
            self.mtp = None
            self.ignored_weight_prefixes = ("model.visual.", "mtp.")

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def forward_mtp(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        assert self.mtp is not None, "MTP module is not enabled on this model"
        inputs_embeds = self.model.embed_tokens(input_ids)
        return self.mtp(inputs_embeds, positions, previous_hidden_states, layer_idx=layer_idx)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)
