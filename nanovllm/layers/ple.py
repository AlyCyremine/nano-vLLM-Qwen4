"""Qwen4 per-layer embedding for one sequence per state slot."""
from dataclasses import dataclass
from math import isfinite, sqrt

import torch
import torch.nn.functional as F

from nanovllm.weights.manifest import PLE, dequantize_q8_0

_U64_MASK = (1 << 64) - 1
_I32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class PLEConfig:
    ngram_size: int
    heads_per_ngram: int
    conv_kernel: int
    eos_token_id: int
    head_dim: int
    hc_count: int
    hidden_size: int
    multipliers: tuple[int, ...]
    head_offsets: tuple[int, ...]
    head_vocab_sizes: tuple[int, ...]
    eps: float = 1e-6

    @property
    def n_heads(self):
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def hc_dim(self):
        return self.hc_count * self.hidden_size

    @property
    def hist(self):
        return (self.conv_kernel - 1) * self.ngram_size

    def __post_init__(self):
        dimensions = (self.ngram_size, self.heads_per_ngram, self.conv_kernel,
                      self.head_dim, self.hc_count, self.hidden_size)
        if any(type(n) is not int or not 1 <= n <= _I32_MAX for n in dimensions):
            raise ValueError("Invalid PLE dimensions")
        if self.ngram_size < 2 or self.n_heads * self.head_dim != self.hidden_size:
            raise ValueError("Invalid PLE n-gram or embedding width")
        if self.hc_dim > _I32_MAX or self.hist > _I32_MAX:
            raise ValueError("PLE convolution dimensions exceed int32")
        if type(self.eos_token_id) is not int or not 0 <= self.eos_token_id <= _I32_MAX:
            raise ValueError("Invalid PLE EOS token")
        if type(self.eps) not in (int, float) or not 0 < self.eps <= 1 or not isfinite(self.eps):
            raise ValueError("Invalid PLE RMS epsilon")
        for name, count in (("multipliers", self.ngram_size), ("head_offsets", self.n_heads),
                            ("head_vocab_sizes", self.n_heads)):
            values = getattr(self, name)
            if (not isinstance(values, (tuple, list)) or len(values) != count
                    or any(type(v) is not int or not 0 <= v <= _U64_MASK for v in values)):
                raise ValueError(f"Invalid PLE {name}")
            object.__setattr__(self, name, tuple(values))

        end = 0
        for offset, size in sorted(zip(self.head_offsets, self.head_vocab_sizes)):
            if size == 0 or offset < end or offset + size > _I32_MAX:
                raise ValueError("Invalid or overlapping PLE head ranges")
            end = offset + size


@dataclass
class PLEState:
    prev_tokens: tuple[int, ...]
    conv_state: torch.Tensor

    @classmethod
    def zeros(cls, cfg: PLEConfig, device=None):
        return cls((), torch.zeros(cfg.hc_dim, cfg.hist, device=device, dtype=torch.float32))

    def reset(self):
        self.conv_state.zero_()
        self.prev_tokens = ()

    def clone(self):
        return PLEState(self.prev_tokens, self.conv_state.clone())

    def copy_from(self, other):
        if (self.conv_state.shape != other.conv_state.shape
                or self.conv_state.device != other.conv_state.device
                or self.conv_state.dtype != torch.float32 or other.conv_state.dtype != torch.float32):
            raise ValueError("Incompatible PLE states")
        self.conv_state.copy_(other.conv_state)
        self.prev_tokens = other.prev_tokens


def compute_ple_rows(token_ids, prev_tokens, cfg: PLEConfig) -> tuple[list[int], tuple[int, ...]]:
    """Hash current-first windows, retaining raw predecessors oldest-first."""
    if isinstance(token_ids, torch.Tensor):
        if token_ids.ndim != 1 or token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected a vector of integer token IDs")
        token_ids = token_ids.tolist()
    history = tuple(prev_tokens)
    limit = cfg.ngram_size - 1
    if len(history) > limit:
        raise ValueError("Too many PLE predecessors")
    tokens = tuple(token_ids)
    if any(type(t) is not int or not 0 <= t <= _I32_MAX for t in history + tokens):
        raise ValueError("Invalid PLE token ID")

    rows = []
    eos = cfg.eos_token_id
    for token in tokens:
        mixed = (token * cfg.multipliers[0]) & _U64_MASK
        cut = False
        for distance in range(1, cfg.ngram_size):
            prev = history[-distance] if distance <= len(history) else eos
            cut = cut or prev == eos
            mixed ^= ((eos if cut else prev) * cfg.multipliers[distance]) & _U64_MASK
            base = (distance - 1) * cfg.heads_per_ngram
            for h in range(base, base + cfg.heads_per_ngram):
                rows.append(mixed % cfg.head_vocab_sizes[h] + cfg.head_offsets[h])
        history = (history + (token,))[-limit:]
    return rows, history


class Qwen4PLE:
    def __init__(self, cfg, lookup_fn, proj_key, proj_value, norm_key, norm_query,
                 norm_conv, conv_weight):
        self.cfg = cfg
        self.lookup_fn = lookup_fn
        self.proj_key = proj_key
        self.proj_value = proj_value
        self.device = norm_key.device
        self.norm_key, self.norm_query, self.norm_conv = (
            self._weight(w, (cfg.hc_count, cfg.hidden_size))
            for w in (norm_key, norm_query, norm_conv)
        )
        if conv_weight.shape not in ((cfg.hc_dim, cfg.conv_kernel),
                                     (cfg.hc_dim, 1, cfg.conv_kernel)):
            raise ValueError("Invalid PLE depthwise convolution layout")
        self.conv_weight = self._weight(conv_weight, (cfg.hc_dim, 1, cfg.conv_kernel))

    def _weight(self, weight, shape):
        if weight.device != self.device or not weight.is_floating_point():
            raise ValueError("Expected floating PLE weights on the same device")
        return weight.float().reshape(shape)

    @classmethod
    def from_resident(cls, store, resident, layer=1):
        cfg = store.ple_config()
        if type(layer) is not int or layer != 1:
            raise ValueError("Expected PLE at blk.1")
        prefix = f"blk.{layer}.ple_"

        def dense(name):
            return resident.dense[prefix + name + ".weight"]

        key, value = dense("key").float(), dense("value").float()
        if key.shape != (cfg.hc_dim, cfg.hidden_size) or value.shape != (cfg.hidden_size, cfg.hidden_size):
            raise ValueError("Invalid PLE projection shapes")

        def lookup(indices):
            raw = store.lookup(PLE, indices)
            return dequantize_q8_0(raw, cfg.head_dim).reshape(-1, cfg.hidden_size).to(key.device)

        return cls(cfg, lookup, lambda x: F.linear(x, key), lambda x: F.linear(x, value),
                   dense("norm_key"), dense("norm_query"), dense("norm_conv"), dense("conv1d"))

    def _norm(self, x, weight):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.cfg.eps) * weight

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def forward(self, token_ids, hidden, state, *, return_intermediates=False,
                check_finite: bool = True):
        cfg = self.cfg
        rows, history = compute_ple_rows(token_ids, state.prev_tokens, cfg)
        count = len(rows) // cfg.n_heads
        shape = (count, cfg.hc_count, cfg.hidden_size)
        if not count or hidden.shape != shape or hidden.device != self.device or not hidden.is_floating_point():
            raise ValueError("Expected floating PLE hidden states [T, hc, D]")
        hidden = hidden.float()
        if check_finite and not torch.isfinite(hidden).all():
            raise ValueError("Non-finite PLE hidden states")
        if (state.conv_state.shape != (cfg.hc_dim, cfg.hist)
                or state.conv_state.dtype != torch.float32 or state.conv_state.device != self.device):
            raise ValueError("Invalid PLE convolution state")

        emb = self.lookup_fn(rows)
        if emb.shape != (count, cfg.hidden_size) or emb.device != self.device or emb.dtype != torch.float32:
            raise ValueError("Expected FP32 PLE embeddings [T, D]")
        key, value = self.proj_key(emb), self.proj_value(emb)
        if key.shape != (count, cfg.hc_dim) or value.shape != (count, cfg.hidden_size):
            raise ValueError("Invalid PLE projection output")
        key = self._norm(key.to(hidden.dtype).reshape(shape), self.norm_key)
        query = self._norm(hidden, self.norm_query)
        score = (key * query).sum(dim=-1, keepdim=True) / sqrt(cfg.hidden_size)
        gate = torch.sigmoid(score.sign() * score.abs().clamp_min(1e-6).sqrt())
        gated = value.to(hidden.dtype)[:, None, :] * gate
        normalized = self._norm(gated, self.norm_conv).reshape(count, cfg.hc_dim)

        padded = torch.cat((state.conv_state, normalized.T), dim=1)
        conv = F.conv1d(padded.unsqueeze(0), self.conv_weight, groups=cfg.hc_dim,
                        dilation=cfg.ngram_size)
        conv_out = F.silu(conv[0].T).reshape(shape)
        output = hidden + (gated + conv_out)
        # Sigmoid and SiLU can mask infinities. Check their inputs and the full
        # convolution buffer before committing either part of the state.
        checked = (emb, score, padded, conv, output)
        if check_finite and not torch.stack([torch.isfinite(x).all() for x in checked]).all():
            raise ValueError("Non-finite PLE computation")
        if return_intermediates:
            output = output, dict(ple_emb=emb, ple_gate=gate, ple_gated_value=gated,
                                  ple_conv_out=conv_out)
        state.conv_state.copy_(padded[:, count:])
        state.prev_tokens = history
        return output

    __call__ = forward
