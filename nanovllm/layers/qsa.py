"""Single-sequence Qwen4 indexed attention with optional dense causal SDPA."""

from dataclasses import InitVar, dataclass, field
from functools import partial
import math
import weakref
from typing import Callable

import torch
import torch.nn.functional as F

from .rotary_embedding import apply_rotary_emb


@dataclass(frozen=True)
class QSAConfig:
    hidden_size: int = 2048
    num_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 256
    rotary_dim: int = 64
    rope_theta: float = 10_000_000.0
    indexer_n_head: int = 4
    indexer_head_dim: int = 128
    indexer_top_k: int = 2048
    compress_ratio: int = 4
    eps: float = 1e-6
    max_seq_len: int = 1024
    kv_dtype: torch.dtype = torch.float16
    compact_index_raw: bool = False

    def __post_init__(self):
        for name in ("hidden_size", "num_heads", "num_kv_heads", "head_dim",
                     "rotary_dim", "indexer_n_head", "indexer_head_dim",
                     "indexer_top_k", "compress_ratio", "max_seq_len"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.compress_ratio <= 1 or self.indexer_top_k % self.compress_ratio:
            raise ValueError("compress_ratio must exceed 1 and divide indexer_top_k")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_kv_heads must divide num_heads")
        if self.rotary_dim % 2 or self.rotary_dim > min(self.head_dim, self.indexer_head_dim):
            raise ValueError("rotary_dim must be even and fit both head dimensions")
        for name in ("rope_theta", "eps"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.kv_dtype not in (torch.float16, torch.float32):
            raise ValueError("kv_dtype must be float16 or float32")
        if type(self.compact_index_raw) is not bool:
            raise ValueError("compact_index_raw must be a bool")


@dataclass
class QSAState:
    """Only the prefix through seq_len is live. Short paths may skip indexing."""

    cfg: QSAConfig
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    indexer_k_raw: torch.Tensor
    indexer_k_pooled: torch.Tensor
    seq_len: int = 0
    _index_valid: bool = True

    @classmethod
    def zeros(cls, cfg: QSAConfig, device):
        kv = torch.zeros(cfg.max_seq_len, cfg.num_kv_heads, cfg.head_dim,
                         dtype=cfg.kv_dtype, device=device)
        rows = cfg.compress_ratio - 1 if cfg.compact_index_raw else cfg.max_seq_len
        raw = torch.zeros(rows, cfg.indexer_head_dim,
                          dtype=torch.float32, device=device)
        pooled = raw.new_zeros(cfg.max_seq_len // cfg.compress_ratio, cfg.indexer_head_dim)
        return cls(cfg, kv, torch.zeros_like(kv), raw, pooled)

    def reset(self):
        self.seq_len = 0
        self._index_valid = True

    def _raw_tail(self, n):
        size = n % self.cfg.compress_ratio
        return self.indexer_k_raw[:size] if self.cfg.compact_index_raw else self.indexer_k_raw[n-size:n]

    def snapshot_commit(self):
        """Save only the incomplete group for an append-only transaction."""
        return self.seq_len, self._index_valid, self._raw_tail(self.seq_len).clone()

    def restore_commit(self, snap):
        """Discard appended rows logically. Committed KV and pools never move."""
        n, valid, tail = snap
        if type(n) is not int or not 0 <= n <= self.seq_len or type(valid) is not bool:
            raise ValueError("Invalid QSA commit snapshot")
        target = self._raw_tail(n)
        if (not isinstance(tail, torch.Tensor) or tail.shape != target.shape
                or tail.dtype != target.dtype or tail.device != target.device):
            raise ValueError("Invalid QSA snapshot tail")
        old_seq_len = self.seq_len
        target.copy_(tail)
        ratio = self.cfg.compress_ratio
        self.indexer_k_pooled[n // ratio:old_seq_len // ratio].zero_()
        self.seq_len, self._index_valid = n, valid

    def clone(self):
        return QSAState(self.cfg, self.k_cache.clone(), self.v_cache.clone(),
                        self.indexer_k_raw.clone(), self.indexer_k_pooled.clone(), self.seq_len,
                        self._index_valid)

    def copy_from(self, other: "QSAState"):
        if self.cfg != other.cfg:
            raise ValueError("Incompatible QSA state configurations")
        n = other.seq_len
        if type(n) is not int or not 0 <= n <= self.cfg.max_seq_len:
            raise ValueError("Invalid source sequence length")
        self.k_cache[:n].copy_(other.k_cache[:n])
        self.v_cache[:n].copy_(other.v_cache[:n])
        rows = n % self.cfg.compress_ratio if self.cfg.compact_index_raw else n
        self.indexer_k_raw[:rows].copy_(other.indexer_k_raw[:rows])
        pools = n // self.cfg.compress_ratio
        self.indexer_k_pooled[:pools].copy_(other.indexer_k_pooled[:pools])
        self._index_valid = other._index_valid
        self.seq_len = n


def _packed_linear(linear, x, *, max_batch=128):
    if len(x) <= max_batch:
        return linear(x)
    return torch.cat([linear(chunk) for chunk in x.split(max_batch)])


def _layout(t):
    return t.data_ptr(), t.shape, t.stride(), t.dtype


@dataclass
class _DecodeGraph:
    graph: torch.cuda.CUDAGraph
    state_ref: weakref.ReferenceType
    k_ref: weakref.ReferenceType
    v_ref: weakref.ReferenceType
    k_layout: tuple
    v_layout: tuple
    x_buf: torch.Tensor
    full_buf: torch.Tensor
    pos_buf: torch.Tensor
    output: torch.Tensor
    gate_out: torch.Tensor | None
    idx: torch.Tensor | None
    zero: torch.Tensor | None

    def matches(self, state, x, full):
        return (self.state_ref() is state
                and self.k_ref() is state.k_cache and self.v_ref() is state.v_cache
                and self.k_layout == _layout(state.k_cache)
                and self.v_layout == _layout(state.v_cache)
                and self.x_buf.dtype == x.dtype
                and self.full_buf.dtype == full.dtype)


@dataclass
class Qwen4QSA:
    cfg: QSAConfig
    proj_q: Callable
    proj_k: Callable
    proj_v: Callable
    proj_o: Callable
    proj_index_q: Callable
    proj_index_k: Callable
    attn_q_norm: torch.Tensor
    attn_k_norm: torch.Tensor
    index_q_norm: torch.Tensor
    index_k_norm: torch.Tensor
    rope_cache: InitVar[tuple[torch.Tensor, torch.Tensor] | None] = None
    cuda_graph_pool: object = field(default=None, repr=False, compare=False)
    cuda_graph_stream: torch.cuda.Stream | None = field(default=None, repr=False, compare=False)
    _cuda_graph: _DecodeGraph | None = field(default=None, init=False, repr=False, compare=False)
    _captures: int = field(default=0, init=False, repr=False, compare=False)
    _replays: int = field(default=0, init=False, repr=False, compare=False)
    _cuda_graph_full: _DecodeGraph | None = field(default=None, init=False, repr=False, compare=False)
    _full_captures: int = field(default=0, init=False, repr=False, compare=False)
    _full_replays: int = field(default=0, init=False, repr=False, compare=False)
    _inv_freq: torch.Tensor = field(init=False, repr=False)
    _cos_cache: torch.Tensor = field(init=False, repr=False)
    _sin_cache: torch.Tensor = field(init=False, repr=False)

    @staticmethod
    def _frequencies(cfg, device):
        lanes = torch.arange(0, cfg.rotary_dim, 2, dtype=torch.float32, device=device)
        return cfg.rope_theta ** (-lanes / cfg.rotary_dim)

    @staticmethod
    def build_rope_cache(cfg: QSAConfig, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Build a read-only pair that can be shared across QSA layers."""
        positions = torch.arange(cfg.max_seq_len, dtype=torch.float32, device=device)
        angles = positions[:, None, None] * Qwen4QSA._frequencies(cfg, device)
        return angles.cos(), angles.sin()

    def __post_init__(self, rope_cache):
        for weight, width in ((self.attn_q_norm, self.cfg.head_dim),
                              (self.attn_k_norm, self.cfg.head_dim),
                              (self.index_q_norm, self.cfg.indexer_head_dim),
                              (self.index_k_norm, self.cfg.indexer_head_dim)):
            if weight.shape != (width,) or weight.device != self.attn_q_norm.device:
                raise ValueError("Invalid QSA normalization weight shape or device")
        device = self.attn_q_norm.device
        self._group_offsets = torch.arange(self.cfg.compress_ratio, device=device)
        self._chunk_stats: list[int] | None = None
        self._inv_freq = self._frequencies(self.cfg, device)
        if rope_cache is None:
            rope_cache = self.build_rope_cache(self.cfg, device)
        shape = (self.cfg.max_seq_len, 1, self.cfg.rotary_dim // 2)
        if (not isinstance(rope_cache, tuple) or len(rope_cache) != 2
                or any(not isinstance(t, torch.Tensor) or t.shape != shape
                       or t.dtype != torch.float32 or t.device != device for t in rope_cache)):
            raise ValueError(f"Expected two float32 RoPE caches with shape {shape} on {device}")
        self._cos_cache, self._sin_cache = rope_cache

    @classmethod
    def from_resident(cls, resident, layer=3, *, max_seq_len=1024, kv_dtype=torch.float16,
                      compact_index_raw: bool = False, rope_cache=None,
                      cuda_graph_pool=None, cuda_graph_stream=None):
        if type(layer) is not int or not 0 <= layer < 40 or layer % 4 != 3:
            raise ValueError("Expected a Qwen4 QSA layer (3, 7, ..., 39)")
        cfg = QSAConfig(max_seq_len=max_seq_len, kv_dtype=kv_dtype,
                        compact_index_raw=compact_index_raw)
        prefix = f"blk.{layer}."

        device = resident.dense[prefix + "attn_q_norm.weight"].device
        if device.type == "meta":
            raise ValueError("QSA weights must be materialized")

        def dense(key, shape):
            name = prefix + key + ".weight"
            weight = resident.dense[name]
            if weight.shape != shape or not weight.is_floating_point() or weight.device != device:
                raise ValueError(f"{name} must be floating point with shape {shape} on {device}")
            return weight.float()

        def packed(key, input_width, output_width):
            name = prefix + key + ".weight"
            bank = resident.bank
            if bank is not None:
                dims = bank.ts[name].dims
                if hasattr(bank, "idx") and name not in bank.idx:
                    raise KeyError(name)
                owner = bank
                linear = partial(bank.linear, name)
            else:
                linear = resident.separate[name]
                dims = (linear.k, linear.n)
                owner = linear
            expected = (input_width, output_width)
            if dims != expected:
                raise ValueError(f"{name} must have packed dimensions {expected}, got {dims}")
            # ResidentV3 exposes the device on the backend. Standalone callables
            # without backend metadata inherit the dense weights' device.
            backend = getattr(owner, "backend", owner)
            if torch.device(getattr(backend, "device", device)) != device:
                raise ValueError(f"{name} must be on {device}")
            max_batch = getattr(bank, "max_batch", 128)
            if type(max_batch) is not int or max_batch <= 0:
                raise ValueError("Expected a positive integer bank.max_batch")
            return partial(_packed_linear, linear, max_batch=max_batch)

        hidden = cfg.hidden_size
        query_width = cfg.num_heads * cfg.head_dim
        kv_shape = (cfg.num_kv_heads * cfg.head_dim, hidden)
        index_width = cfg.indexer_head_dim
        return cls(
            cfg, packed("attn_q", hidden, 2 * query_width),
            partial(F.linear, weight=dense("attn_k", kv_shape)),
            partial(F.linear, weight=dense("attn_v", kv_shape)),
            packed("attn_output", query_width, hidden),
            partial(F.linear, weight=dense("indexer.q_proj", (cfg.indexer_n_head * index_width, hidden))),
            partial(F.linear, weight=dense("indexer.k_proj", (index_width, hidden))),
            dense("attn_q_norm", (cfg.head_dim,)), dense("attn_k_norm", (cfg.head_dim,)),
            dense("indexer.q_norm", (index_width,)), dense("indexer.k_norm", (index_width,)),
            rope_cache=rope_cache, cuda_graph_pool=cuda_graph_pool, cuda_graph_stream=cuda_graph_stream,
        )

    @staticmethod
    def _project(linear, x, width):
        result = linear(x)
        if result.shape != (len(x), width) or result.device != x.device:
            raise ValueError(f"Expected projection [T, {width}] on {x.device}")
        return result

    def _norm_rope(self, x, weight, positions):
        x = F.rms_norm(x.float(), (x.size(-1),), weight.float(), self.cfg.eps)
        dim = self.cfg.rotary_dim
        rotated = apply_rotary_emb(x[..., :dim], self._cos_cache[positions], self._sin_cache[positions])
        return torch.cat((rotated, x[..., dim:]), dim=-1)

    def _norm_rope_indexed(self, x, weight, pos_buf):
        x = F.rms_norm(x.float(), (x.size(-1),), weight.float(), self.cfg.eps)
        dim = self.cfg.rotary_dim
        rotated = apply_rotary_emb(x[..., :dim], self._cos_cache.index_select(0, pos_buf),
                                   self._sin_cache.index_select(0, pos_buf))
        return torch.cat((rotated, x[..., dim:]), dim=-1)

    @property
    def cuda_graph_captures(self):
        return self._captures

    @property
    def cuda_graph_replays(self):
        return self._replays

    @property
    def cuda_graph_full_captures(self) -> int:
        return self._full_captures

    @property
    def cuda_graph_full_replays(self) -> int:
        return self._full_replays

    # Call clear_cuda_graphs() before rebinding weights referenced by either graph.
    def clear_cuda_graphs(self):
        """Drop static storage and executable. Counts are cumulative for this layer."""
        self._cuda_graph = None
        self._cuda_graph_full = None

    def _capture_decode(self, x, full, state, *, include_attention=False):
        cfg, device = self.cfg, x.device
        if self.cuda_graph_pool is None:
            self.cuda_graph_pool = torch.cuda.graph_pool_handle()
        if self.cuda_graph_stream is None:
            self.cuda_graph_stream = torch.cuda.Stream(device=device)
        capture_stream = self.cuda_graph_stream
        if capture_stream.device != device or capture_stream == torch.cuda.default_stream(device):
            raise ValueError("Expected a non-default CUDA capture stream on the QSA device")
        caller_stream = torch.cuda.current_stream(device)
        graph = torch.cuda.CUDAGraph()
        # Static buffers live outside the scratch pool shared by serial layers.
        x_buf, full_buf = x.clone(), full.clone()
        pos_buf = torch.empty((1,), dtype=torch.int64, device=device)
        cap = min(cfg.max_seq_len, cfg.indexer_top_k) if include_attention else 1
        if include_attention:
            idx = torch.arange(cap, dtype=torch.int64, device=device)
            zero = torch.zeros((), dtype=cfg.kv_dtype, device=device)
            output = torch.empty((1, cfg.num_heads * cfg.head_dim), dtype=torch.float32, device=device)
            gate_out = None
        else:
            idx = zero = None
            output = torch.empty((1, cfg.num_heads, cfg.head_dim), dtype=torch.float32, device=device)
            gate_out = torch.empty_like(output)
        shape = (1, cfg.num_kv_heads, cfg.head_dim)
        kv_width = cfg.num_kv_heads * cfg.head_dim

        def segment(pos, keys, values):
            q, gate = full_buf.reshape(1, cfg.num_heads, 2, cfg.head_dim).unbind(dim=2)
            q = self._norm_rope_indexed(q, self.attn_q_norm, pos)
            if not include_attention:
                output.copy_(q)
                gate_out.copy_(gate)
            k = self._project(self.proj_k, x_buf, kv_width).reshape(shape)
            k = self._norm_rope_indexed(k, self.attn_k_norm, pos).to(cfg.kv_dtype)
            v = self._project(self.proj_v, x_buf, kv_width).reshape(shape).to(cfg.kv_dtype)
            keys.index_copy_(0, pos, k)
            values.index_copy_(0, pos, v)
            if include_attention:
                valid = idx <= pos
                # Masked logits alone cannot prevent zero * NaN in the value reduction.
                keep = valid[:, None, None]
                keys = torch.where(keep, keys[:cap], zero).float().transpose(0, 1)
                values = torch.where(keep, values[:cap], zero).float().transpose(0, 1)
                attended = F.scaled_dot_product_attention(
                    q.transpose(0, 1), keys, values, attn_mask=valid.view(1, 1, cap),
                    is_causal=False, enable_gqa=True,
                ).transpose(0, 1)
                output.copy_((attended * gate.float().sigmoid()).flatten(1))

        capture_stream.wait_stream(caller_stream)
        try:
            with torch.cuda.stream(capture_stream):
                k_dummy = torch.empty((cap, *shape[1:]), dtype=cfg.kv_dtype, device=device)
                v_dummy = torch.empty_like(k_dummy)
                pos_zero = torch.zeros((1,), dtype=torch.int64, device=device)
                for _ in range(3):
                    segment(pos_zero, k_dummy, v_dummy)
                del k_dummy, v_dummy, pos_zero
            with torch.cuda.graph(graph, pool=self.cuda_graph_pool, stream=capture_stream):
                with torch.inference_mode(state.k_cache.is_inference() or state.v_cache.is_inference()):
                    segment(pos_buf, state.k_cache, state.v_cache)
        finally:
            caller_stream.wait_stream(capture_stream)
        return _DecodeGraph(graph, weakref.ref(state), weakref.ref(state.k_cache), weakref.ref(state.v_cache),
                            _layout(state.k_cache), _layout(state.v_cache),
                            x_buf, full_buf, pos_buf, output, gate_out, idx, zero)

    @staticmethod
    def _replay(entry, x, full, start):
        entry.x_buf.copy_(x)
        entry.full_buf.copy_(full)
        entry.pos_buf.fill_(start)
        entry.graph.replay()

    def _graph_decode(self, x, full, state, start):
        if self._cuda_graph is None or not self._cuda_graph.matches(state, x, full):
            self._cuda_graph = None
            # Graph bookkeeping and inputs must remain mutable across inference contexts.
            with torch.cuda.device(x.device), torch.inference_mode(False), torch.no_grad():
                self._cuda_graph = self._capture_decode(x, full, state)
            self._captures += 1
        entry = self._cuda_graph
        self._replay(entry, x, full, start)
        self._replays += 1
        return entry.output, entry.gate_out

    def _graph_decode_full(self, x, full, state, start):
        if self._cuda_graph_full is None or not self._cuda_graph_full.matches(state, x, full):
            self._cuda_graph_full = None
            # Graph bookkeeping and inputs must remain mutable across inference contexts.
            with torch.cuda.device(x.device), torch.inference_mode(False), torch.no_grad():
                self._cuda_graph_full = self._capture_decode(x, full, state, include_attention=True)
            self._full_captures += 1
        entry = self._cuda_graph_full
        self._replay(entry, x, full, start)
        self._full_replays += 1
        return entry.output

    def _pool(self, state, raw, end):
        ratio = self.cfg.compress_ratio
        start = state.seq_len
        first = start // ratio
        count = end // ratio
        # Carry the incomplete group from the preceding call into the first new pool.
        members = torch.cat((state._raw_tail(start), raw)) if start % ratio else raw
        complete = (count - first) * ratio
        tail = members[complete:]
        if first == count:
            return state.indexer_k_pooled[first:first], tail
        groups = members[:complete].reshape(count - first, ratio, raw.size(-1))
        starts = torch.arange(first, count, device=raw.device) * ratio
        new = self._norm_rope(groups.mean(dim=1, keepdim=True), self.index_k_norm, starts)
        return new.squeeze(1), tail

    def _rank(self, query, pooled, positions, *, all_causal: bool = False):
        ratio = self.cfg.compress_ratio
        scores = (query @ pooled.T).relu_().sum(dim=1) / math.sqrt(self.cfg.indexer_head_dim)
        if not all_causal:
            blocks = torch.arange(len(pooled), device=query.device)
            scores.masked_fill_((blocks + 1) * ratio > positions[:, None] + 1, -torch.inf)
        n_top = min(len(pooled), self.cfg.indexer_top_k // ratio)
        # Resolve ties in block order, independent of the number of future pools.
        top = scores.argsort(dim=1, descending=True, stable=True)[:, :n_top]
        return scores, top

    def _decode_indices(self, query, pooled, positions, end, *, fixed: bool = False):
        ratio = self.cfg.compress_ratio
        # fixed=True requires positions == [end - 1], guaranteed by forward.
        # Rechecking the device value here would synchronize each decode step.
        if (fixed and len(query) == 1 and end > self.cfg.indexer_top_k
                and len(pooled) == end // ratio and len(pooled) >= self.cfg.indexer_top_k // ratio):
            _, top = self._rank(query, pooled, positions, all_causal=True)
            blocks = top[0].sort().values
        else:
            scores, top = self._rank(query, pooled, positions)
            blocks = top[scores.gather(1, top).isfinite()].sort().values
        tokens = (blocks[:, None] * ratio + self._group_offsets).flatten()
        if end % ratio == 0:
            return tokens
        tail = torch.arange(end - end % ratio, end, device=query.device)
        return torch.cat((tokens, tail))

    def _pick(self, query, pooled, positions):
        scores, top = self._rank(query, pooled, positions)
        picked = torch.zeros_like(scores, dtype=torch.bool)
        picked.scatter_(1, top, scores.gather(1, top).isfinite())
        return scores, top, picked

    def _visible(self, picked, positions, begin, end):
        ratio = self.cfg.compress_ratio
        cells = torch.arange(begin, end, device=positions.device)
        tail_start = ((positions + 1) // ratio * ratio)[:, None]
        visible = (cells >= tail_start) & (cells <= positions[:, None])
        groups = picked[:, begin // ratio:end // ratio]
        visible[:, :groups.size(1) * ratio] |= groups.repeat_interleave(ratio, dim=1)
        return visible

    def _select(self, query, pooled, positions, end):
        scores, top, picked = self._pick(query, pooled, positions)
        selected = self._visible(picked, positions, 0, end)
        mask = scores.new_full((len(query), end), -torch.inf)
        return scores, top, mask.masked_fill_(selected, 0.0)

    def _chunked_attention(self, q, state, picked, positions, end, *, chunked_skip_empty: bool = True):
        if type(chunked_skip_empty) is not bool:
            raise ValueError("Expected boolean chunked_skip_empty")
        stats = self._chunk_stats
        cfg = self.cfg
        # Keep whole groups for custom ratios too (512 rows for Qwen4).
        k_block = max(512 // cfg.compress_ratio, 1) * cfg.compress_ratio
        grouped = q.transpose(0, 1).reshape(cfg.num_kv_heads, -1, len(q), cfg.head_dim)
        # Fold query heads into rows so matmul never expands KV across heads.
        queries = grouped.flatten(1, 2)
        scale = 1 / math.sqrt(cfg.head_dim)
        m = q.new_full((*grouped.shape[:-1], 1), -torch.inf)
        z = torch.zeros_like(m)
        u = torch.zeros_like(grouped, memory_format=torch.contiguous_format)
        for begin in range(0, end, k_block):
            stop = min(begin + k_block, end)
            visible = self._visible(picked, positions, begin, stop)
            if chunked_skip_empty or stats is not None:
                empty = not visible.any()
                if stats is not None:
                    stats[0] += 1
                    stats[1] += int(empty)
                if chunked_skip_empty and empty:
                    continue
            keys = state.k_cache[begin:stop].float().transpose(0, 1)
            values = state.v_cache[begin:stop].float().transpose(0, 1)
            weights = torch.bmm(queries, keys.transpose(1, 2)).mul_(scale)
            weights = weights.view(*grouped.shape[:-1], stop - begin)
            weights.masked_fill_(~visible, -torch.inf)
            block_max = weights.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m, block_max)
            # Before the first visible key, subtract zero to avoid -inf - (-inf).
            # An empty block after a valid one must preserve that row (alpha=1).
            shift = torch.where(m_new.isfinite(), m_new, 0.0)
            alpha = (m - shift).exp()
            weights.sub_(shift).exp_()
            u.mul_(alpha).flatten(1, 2).baddbmm_(weights.flatten(1, 2), values)
            z.mul_(alpha).add_(weights.sum(dim=-1, keepdim=True))
            m = m_new
            del weights, keys, values
        if not (z > 0).all():
            raise RuntimeError("Invalid online softmax denominator")
        return u.div_(z).reshape(cfg.num_heads, len(q), cfg.head_dim).transpose(0, 1)

    @torch.no_grad()
    def forward(self, x, state: QSAState, *, positions=None, return_intermediates=False,
                fast_path: bool = False, sparse_decode: bool = True, chunked_attn: bool = False,
                pooled_view: bool = True, fixed_sparse_decode: bool = True,
                chunked_skip_empty: bool = True, qsa_cuda_graph: bool = False,
                qsa_cuda_graph_full: bool = False):
        """Append a contiguous chunk and optionally return (output, trace)."""
        cfg = self.cfg
        if any(type(flag) is not bool for flag in (pooled_view, fixed_sparse_decode,
                                                    chunked_skip_empty, qsa_cuda_graph, qsa_cuda_graph_full)):
            raise ValueError("Expected boolean QSA options")
        if state.cfg != cfg or x.device != state.k_cache.device or x.device != self._inv_freq.device:
            raise ValueError("QSA configuration or device mismatch")
        if x.ndim != 2 or x.size(1) != cfg.hidden_size or not len(x) or not x.is_floating_point():
            raise ValueError("Expected floating point input [T, hidden_size] with T > 0")
        start = state.seq_len
        if type(start) is not int or start < 0:
            raise ValueError("Invalid QSA sequence length")
        end = start + len(x)
        if end > cfg.max_seq_len:
            raise ValueError(f"Sequence length {end} exceeds max_seq_len={cfg.max_seq_len}")
        use_fast = fast_path and not return_intermediates and end <= cfg.indexer_top_k
        use_sparse = (not use_fast and not return_intermediates and sparse_decode
                      and len(x) == 1 and end > cfg.indexer_top_k)
        use_chunked = not use_fast and not return_intermediates and chunked_attn and len(x) > 1
        if not use_fast and start > 0 and not state._index_valid:
            raise ValueError("Cannot switch from fast_path to indexed QSA without resetting state")
        pos = slice(start, end)
        if not use_fast or positions is not None:
            pos = torch.arange(start, end, device=x.device)
        if positions is not None:
            supplied = torch.as_tensor(positions, device=x.device)
            if supplied.dtype not in (torch.int32, torch.int64) or not torch.equal(supplied, pos):
                raise ValueError("positions must be contiguous and start at state.seq_len")

        first, count = start // cfg.compress_ratio, end // cfg.compress_ratio
        use_view = pooled_view and not return_intermediates
        update_index = not use_fast or cfg.max_seq_len > cfg.indexer_top_k
        try:
            with torch.autocast(device_type=x.device.type, enabled=False):
                x = x.detach().float().contiguous()
                if update_index:
                    raw = self._project(self.proj_index_k, x, cfg.indexer_head_dim).float()
                    new_pools, tail = self._pool(state, raw, end)
                    if use_view and count > first:
                        state.indexer_k_pooled[first:count].copy_(new_pools)
                if not use_fast:
                    pooled = (state.indexer_k_pooled[:count] if use_view else
                              torch.cat((state.indexer_k_pooled[:first], new_pools)))
                    index_q = self._project(self.proj_index_q, x, cfg.indexer_n_head * cfg.indexer_head_dim)
                    index_q = index_q.reshape(len(x), cfg.indexer_n_head, cfg.indexer_head_dim)
                    index_q = self._norm_rope(index_q, self.index_q_norm, pos)
                    if use_sparse:
                        selected = self._decode_indices(index_q, pooled, pos, end, fixed=fixed_sparse_decode)
                    elif use_chunked:
                        _, _, picked = self._pick(index_q, pooled, pos)
                    else:
                        scores, top, mask = self._select(index_q, pooled, pos, end)

                full = self._project(self.proj_q, x, cfg.num_heads * 2 * cfg.head_dim)
                graph = qsa_cuda_graph and x.device.type == "cuda" and len(x) == 1 and not return_intermediates
                full_graph = graph and qsa_cuda_graph_full and use_fast
                if full_graph:
                    gated = self._graph_decode_full(x, full, state, start)
                else:
                    if graph and (use_fast or use_sparse):
                        q, gate = self._graph_decode(x, full, state, start)
                    else:
                        q, gate = full.reshape(len(x), cfg.num_heads, 2, cfg.head_dim).unbind(dim=2)
                        q = self._norm_rope(q, self.attn_q_norm, pos)
                        shape = (len(x), cfg.num_kv_heads, cfg.head_dim)
                        kv_width = cfg.num_kv_heads * cfg.head_dim
                        k = self._project(self.proj_k, x, kv_width).reshape(shape)
                        k = self._norm_rope(k, self.attn_k_norm, pos).to(cfg.kv_dtype)
                        v = self._project(self.proj_v, x, kv_width).reshape(shape).to(cfg.kv_dtype)
                        if use_fast or use_sparse or use_chunked:
                            # Only the inactive suffix is writable until the output projection succeeds.
                            state.k_cache[start:end].copy_(k)
                            state.v_cache[start:end].copy_(v)
                    if use_chunked:
                        attended = self._chunked_attention(q, state, picked, pos, end,
                                                           chunked_skip_empty=chunked_skip_empty)
                    elif use_fast or use_sparse:
                        rows = selected if use_sparse else slice(end)
                        keys = state.k_cache[rows].float().transpose(0, 1)
                        values = state.v_cache[rows].float().transpose(0, 1)
                        causal = start == 0 and len(x) > 1
                        mask = None
                        if start and len(x) > 1:
                            rows = torch.arange(start, end, device=x.device)
                            mask = torch.arange(end, device=x.device) <= rows[:, None]
                        attended = F.scaled_dot_product_attention(
                            q.transpose(0, 1), keys, values, attn_mask=mask,
                            is_causal=causal, enable_gqa=True,
                        ).transpose(0, 1)
                    else:
                        keys = torch.cat((state.k_cache[:start], k)).float().transpose(0, 1)
                        values = torch.cat((state.v_cache[:start], v)).float().transpose(0, 1)
                        # Broadcast each KV head across its contiguous group of query heads.
                        grouped = q.transpose(0, 1).reshape(cfg.num_kv_heads, -1, len(x), cfg.head_dim)
                        logits = grouped @ keys[:, None].transpose(-2, -1)
                        logits.mul_(1 / math.sqrt(cfg.head_dim)).add_(mask)
                        attended = logits.softmax(dim=-1) @ values[:, None]
                        attended = attended.reshape(cfg.num_heads, len(x), cfg.head_dim).transpose(0, 1)
                    gated = (attended * gate.float().sigmoid()).flatten(1).contiguous()
                out = self._project(self.proj_o, gated, cfg.hidden_size)
                # Replay overwrites gated, including any offset views returned by proj_o.
                if full_graph and out.untyped_storage().data_ptr() == gated.untyped_storage().data_ptr():
                    out = out.clone()

            if not (use_fast or use_sparse or use_chunked):
                state.k_cache[start:end].copy_(k)
                state.v_cache[start:end].copy_(v)
            if update_index:
                if cfg.compact_index_raw:
                    state._raw_tail(end).copy_(tail)
                else:
                    state.indexer_k_raw[start:end].copy_(raw)
                if not use_view and count > first:
                    state.indexer_k_pooled[first:count].copy_(new_pools)
            state._index_valid = update_index
            state.seq_len = end
        except BaseException:
            if update_index and count > first:
                state.indexer_k_pooled[first:count].zero_()
            raise
        if return_intermediates:
            return out, dict(indexer_k_raw=raw, indexer_q=index_q, indexer_k=pooled,
                             indexer_score=scores, indexer_top_k=top, indexer_sel=mask,
                             q_qsa=q, attn_output=out)
        return out

    __call__ = forward
