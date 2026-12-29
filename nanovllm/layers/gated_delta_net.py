import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.layers.layernorm import RMSNormGated
from nanovllm.layers.linear import ReplicatedLinear, RowParallelLinear
from nanovllm.utils.context import get_context


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """L2 normalization matching FLA / Transformers Qwen3.5 implementation."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_recurrent_gated_delta_step(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-step batched Gated DeltaNet recurrence (decode path).

    Args:
        query: [B, H, Dk]
        key:   [B, H, Dk]
        value: [B, H, Dv]
        g:     [B, H] (float32 log decay, <= 0)
        beta:  [B, H] (sigmoid update rate)
        state: [B, H, Dk, Dv] (float32)

    Returns:
        out:       [B, H, Dv] (query.dtype)
        new_state: [B, H, Dk, Dv] (float32)
    """
    orig_dtype = query.dtype
    q = l2norm(query, dim=-1, eps=1e-6).float()
    k = l2norm(key, dim=-1, eps=1e-6).float()
    v = value.float()
    beta_f = beta.float().unsqueeze(-1)  # [B, H, 1]
    decay = g.float().exp().unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]

    scale = q.shape[-1] ** -0.5
    q = q * scale

    state = state.float() * decay
    kv_mem = (state * k.unsqueeze(-1)).sum(dim=-2)  # [B, H, Dv]
    delta = (v - kv_mem) * beta_f  # [B, H, Dv]
    state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (state * q.unsqueeze(-1)).sum(dim=-2)  # [B, H, Dv]
    return out.to(orig_dtype), state


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunkwise parallel Gated DeltaNet for prefill (matches Transformers Qwen3.5).

    Args:
        query:         [B, L, H, Dk]
        key:           [B, L, H, Dk]
        value:         [B, L, H, Dv]
        g:             [B, L, H] (float32)
        beta:          [B, L, H]
        initial_state: [B, H, Dk, Dv] (float32) or None

    Returns:
        out:        [B, L, H, Dv] (query.dtype)
        last_state: [B, H, Dk, Dv] (float32)
    """
    orig_dtype = query.dtype
    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, seq_len, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))

    total_len = seq_len + pad_size
    scale = k_head_dim ** -0.5
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    num_chunks = total_len // chunk_size
    query, key, value, k_beta, v_beta = [
        x.reshape(batch_size, num_heads, num_chunks, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(batch_size, num_heads, num_chunks, chunk_size)
    upper_mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(upper_mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    if initial_state is None:
        last_state = torch.zeros(
            batch_size, num_heads, k_head_dim, v_head_dim, dtype=torch.float32, device=query.device
        )
    else:
        last_state = initial_state.to(dtype=torch.float32, device=query.device).clone()

    core_attn_out = torch.zeros_like(value)
    for i in range(num_chunks):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        g_i = g[:, :, i]
        attn_i = (q_i @ k_i.transpose(-1, -2)) * decay_mask[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g_i.unsqueeze(-1).exp()) @ last_state
        core_attn_out[:, :, i] = attn_inter + attn_i @ v_new
        last_state = (
            last_state * g_i[:, :, -1, None, None].exp()
            + (k_i * (g_i[:, :, -1, None] - g_i).exp().unsqueeze(-1)).transpose(-1, -2) @ v_new
        )

    core_attn_out = core_attn_out.reshape(batch_size, num_heads, total_len, v_head_dim)
    core_attn_out = core_attn_out[:, :, :seq_len]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(orig_dtype)
    return core_attn_out, last_state


class GatedDeltaNet(nn.Module):
    """Qwen3.5 Gated DeltaNet linear attention layer with slot-based hybrid state."""

    def __init__(
        self,
        hidden_size: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
        backend: str = "torch",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = conv_kernel_size
        self.backend = backend

        self.in_proj_qkv = ReplicatedLinear(hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = ReplicatedLinear(hidden_size, self.value_dim, bias=False)
        self.in_proj_a = ReplicatedLinear(hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = ReplicatedLinear(hidden_size, self.num_v_heads, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        # Preserve official checkpoint dtypes: dt_bias=bf16, A_log=fp32, norm.weight=fp32
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.norm = RMSNormGated(self.head_v_dim, eps=rms_norm_eps)
        self.out_proj = RowParallelLinear(self.value_dim, hidden_size, bias=False)

        # Bound by ModelRunner.allocate_kv_cache() for hybrid state pools:
        # conv_state:              [num_slots, conv_dim, conv_kernel_size - 1] (model_dtype)
        # recurrent_state:         [num_slots, num_v_heads, head_k_dim, head_v_dim] (float32)
        # verify_conv_states:      [num_slots, K + 1, conv_dim, conv_kernel_size - 1] (model_dtype)
        # verify_recurrent_states: [num_slots, K + 1, num_v_heads, head_k_dim, head_v_dim] (float32)
        self.conv_state = torch.tensor([])
        self.recurrent_state = torch.tensor([])
        self.verify_conv_states = torch.tensor([])
        self.verify_recurrent_states = torch.tensor([])

    def _compute_g_beta(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        return g, beta

    def _forward_decode(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        slot_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        bs = mixed_qkv.shape[0]
        has_pool = self.conv_state.numel() > 0 and slot_ids is not None
        conv_w = self.conv1d.weight.squeeze(1)  # [conv_dim, k]

        if has_pool:
            slots = slot_ids.long()
            prev_conv = self.conv_state[slots]  # [B, C, k-1]
            window = torch.cat([prev_conv, mixed_qkv.unsqueeze(-1)], dim=-1)  # [B, C, k]
            self.conv_state[slots] = window[:, :, 1:]
        else:
            prev_conv = torch.zeros(
                bs, self.conv_dim, self.conv_kernel_size - 1, dtype=mixed_qkv.dtype, device=mixed_qkv.device
            )
            window = torch.cat([prev_conv, mixed_qkv.unsqueeze(-1)], dim=-1)

        conv_out = F.silu((window * conv_w).sum(dim=-1))  # [B, C]
        q, k, v = torch.split(conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(bs, self.num_k_heads, self.head_k_dim)
        k = k.reshape(bs, self.num_k_heads, self.head_k_dim)
        v = v.reshape(bs, self.num_v_heads, self.head_v_dim)

        if self.num_v_heads // self.num_k_heads > 1:
            rep = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)

        g, beta = self._compute_g_beta(a, b)
        if has_pool:
            state = self.recurrent_state[slots]  # [B, H, Dk, Dv]
        else:
            state = torch.zeros(
                bs, self.num_v_heads, self.head_k_dim, self.head_v_dim, dtype=torch.float32, device=q.device
            )

        core_out, new_state = torch_recurrent_gated_delta_step(q, k, v, g, beta, state)
        if has_pool:
            self.recurrent_state[slots] = new_state

        core_out = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return core_out.reshape(bs, self.value_dim)

    def _forward_prefill(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        slot_ids: torch.Tensor | None,
        has_initial_state: torch.Tensor | None,
    ) -> torch.Tensor:
        total_tokens = mixed_qkv.shape[0]
        has_pool = self.conv_state.numel() > 0 and slot_ids is not None
        out_tokens = torch.empty(total_tokens, self.value_dim, dtype=mixed_qkv.dtype, device=mixed_qkv.device)

        seqlens = cu_seqlens_q.tolist()
        slots_list = slot_ids.tolist() if has_pool else [-1] * (len(seqlens) - 1)
        init_flags = has_initial_state.tolist() if has_initial_state is not None else [False] * (len(seqlens) - 1)

        for idx in range(len(seqlens) - 1):
            start, end = seqlens[idx], seqlens[idx + 1]
            seq_len = end - start
            slot = slots_list[idx]
            use_init = bool(init_flags[idx]) and slot >= 0 and has_pool

            x_seq = mixed_qkv[start:end].transpose(0, 1).unsqueeze(0)  # [1, C, L]
            if use_init:
                prev_conv = self.conv_state[slot].unsqueeze(0)  # [1, C, k-1]
                x_padded = torch.cat([prev_conv, x_seq], dim=-1)
            else:
                x_padded = F.pad(x_seq, (self.conv_kernel_size - 1, 0))

            if slot >= 0 and has_pool:
                self.conv_state[slot].copy_(x_padded[0, :, -(self.conv_kernel_size - 1):])

            conv_out = F.silu(
                F.conv1d(x_padded, self.conv1d.weight, bias=None, padding=0, groups=self.conv_dim)
            )
            conv_out = conv_out.transpose(1, 2)  # [1, L, C]

            q, k, v = torch.split(conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q.reshape(1, seq_len, self.num_k_heads, self.head_k_dim)
            k = k.reshape(1, seq_len, self.num_k_heads, self.head_k_dim)
            v = v.reshape(1, seq_len, self.num_v_heads, self.head_v_dim)

            if self.num_v_heads // self.num_k_heads > 1:
                rep = self.num_v_heads // self.num_k_heads
                q = q.repeat_interleave(rep, dim=2)
                k = k.repeat_interleave(rep, dim=2)

            g_seq, beta_seq = self._compute_g_beta(a[start:end].unsqueeze(0), b[start:end].unsqueeze(0))
            init_state = self.recurrent_state[slot].unsqueeze(0) if use_init else None

            core_out, last_state = torch_chunk_gated_delta_rule(
                q, k, v, g_seq, beta_seq, initial_state=init_state
            )
            if slot >= 0 and has_pool:
                self.recurrent_state[slot].copy_(last_state[0])

            z_seq = z[start:end].reshape(-1, self.head_v_dim)
            normed = self.norm(core_out.reshape(-1, self.head_v_dim), z_seq)
            out_tokens[start:end] = normed.reshape(seq_len, self.value_dim)

        return out_tokens

    def _forward_verify(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        slot_ids: torch.Tensor,
        num_verify_tokens: int,
    ) -> torch.Tensor:
        """Multi-token batched speculative verify with zero-replay intermediate state checkpointing.

        Advances each active sequence through `L = K + 1` steps without mutating
        the committed `conv_state` / `recurrent_state` slots; instead saves every
        step `t in 0..K` into `verify_conv_states[slots, t]` and
        `verify_recurrent_states[slots, t]` so the verifier can commit exact
        per-sequence accepted states in a single vectorized gather.
        """
        assert self.conv_state.numel() > 0 and self.verify_conv_states.numel() > 0
        bs = slot_ids.shape[0]
        L = num_verify_tokens
        slots = slot_ids.long()

        mixed_qkv = mixed_qkv.reshape(bs, L, self.conv_dim)
        z_seq = z.reshape(bs, L, self.value_dim)
        a_seq = a.reshape(bs, L, self.num_v_heads)
        b_seq = b.reshape(bs, L, self.num_v_heads)

        conv_w = self.conv1d.weight.squeeze(1)  # [conv_dim, k]
        conv_s = self.conv_state[slots].clone()  # [B, C, k-1]
        rec_s = self.recurrent_state[slots].clone()  # [B, H, Dk, Dv]

        g_all, beta_all = self._compute_g_beta(a_seq, b_seq)  # [B, L, H]
        core_outs = torch.empty(
            bs, L, self.num_v_heads, self.head_v_dim, dtype=mixed_qkv.dtype, device=mixed_qkv.device
        )

        rep = self.num_v_heads // self.num_k_heads
        for t in range(L):
            window = torch.cat([conv_s, mixed_qkv[:, t].unsqueeze(-1)], dim=-1)  # [B, C, k]
            conv_s = window[:, :, 1:]
            self.verify_conv_states[slots, t] = conv_s

            conv_out = F.silu((window * conv_w).sum(dim=-1))  # [B, C]
            q_t, k_t, v_t = torch.split(conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q_t = q_t.reshape(bs, self.num_k_heads, self.head_k_dim)
            k_t = k_t.reshape(bs, self.num_k_heads, self.head_k_dim)
            v_t = v_t.reshape(bs, self.num_v_heads, self.head_v_dim)
            if rep > 1:
                q_t = q_t.repeat_interleave(rep, dim=1)
                k_t = k_t.repeat_interleave(rep, dim=1)

            out_t, rec_s = torch_recurrent_gated_delta_step(
                q_t, k_t, v_t, g_all[:, t], beta_all[:, t], rec_s
            )
            self.verify_recurrent_states[slots, t] = rec_s
            core_outs[:, t] = out_t

        normed = self.norm(core_outs.reshape(-1, self.head_v_dim), z_seq.reshape(-1, self.head_v_dim))
        return normed.reshape(bs * L, self.value_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = get_context()
        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states)
        a = self.in_proj_a(hidden_states)
        b = self.in_proj_b(hidden_states)

        if context.is_verify:
            assert context.state_slot_ids is not None and context.num_verify_tokens > 0
            core_out = self._forward_verify(
                mixed_qkv,
                z,
                a,
                b,
                context.state_slot_ids,
                context.num_verify_tokens,
            )
        elif context.is_prefill:
            assert context.cu_seqlens_q is not None
            core_out = self._forward_prefill(
                mixed_qkv,
                z,
                a,
                b,
                context.cu_seqlens_q,
                context.state_slot_ids,
                context.has_initial_state,
            )
        else:
            core_out = self._forward_decode(mixed_qkv, z, a, b, context.state_slot_ids)

        return self.out_proj(core_out)
