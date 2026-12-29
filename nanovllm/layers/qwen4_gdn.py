"""Qwen4 Gated DeltaNet for a single sequence, including its causal history."""
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F

from nanovllm.layers.hyper_connection import _check_eps, _check_tensor, _project
from nanovllm.layers.layernorm import RMSNormGated


@dataclass
class GDNState:
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor

    @classmethod
    def zeros(cls, conv_dim, conv_kernel_size, num_v_heads, head_k_dim, head_v_dim,
              device="cpu"):
        dims = (conv_dim, conv_kernel_size, num_v_heads, head_k_dim, head_v_dim)
        if any(type(n) is not int or n <= 0 for n in dims) or conv_kernel_size < 2:
            raise ValueError("Expected positive dimensions and convolution history")
        return cls(
            torch.zeros(conv_dim, conv_kernel_size - 1, device=device, dtype=torch.float32),
            torch.zeros(num_v_heads, head_k_dim, head_v_dim, device=device, dtype=torch.float32),
        )

    def _validate(self):
        _check_tensor(self.conv_state, "conv_state", 2)
        _check_tensor(self.recurrent_state, "recurrent_state", 3, self.conv_state.device)
        for tensor in (self.conv_state, self.recurrent_state):
            if tensor.dtype != torch.float32 or tensor.requires_grad or not tensor.is_contiguous():
                raise ValueError("State must be writable contiguous FP32 without gradients")
        start = self.conv_state.data_ptr()
        other = self.recurrent_state.data_ptr()
        if start < other + self.recurrent_state.nbytes and other < start + self.conv_state.nbytes:
            raise ValueError("Convolution and recurrent state must not overlap")

    @torch.inference_mode()
    def reset(self):
        self._validate()
        self.conv_state.zero_()
        self.recurrent_state.zero_()

    def clone(self):
        self._validate()
        return GDNState(self.conv_state.clone(), self.recurrent_state.clone())

    @torch.inference_mode()
    def copy_from(self, other):
        if not isinstance(other, GDNState):
            raise TypeError("Expected GDNState")
        self._validate()
        other._validate()
        if (self.conv_state.device != other.conv_state.device
                or self.conv_state.shape != other.conv_state.shape
                or self.recurrent_state.shape != other.recurrent_state.shape):
            raise ValueError("Incompatible GDN states")
        # A snapshot may be a view into a slot pool. Stage overlapping sources
        # before either write so that a copy cannot clobber the second source.
        conv, recurrent = other.conv_state, other.recurrent_state
        for target in (self.conv_state, self.recurrent_state):
            if target.untyped_storage().data_ptr() == conv.untyped_storage().data_ptr():
                conv = conv.clone()
            if target.untyped_storage().data_ptr() == recurrent.untyped_storage().data_ptr():
                recurrent = recurrent.clone()
        self.conv_state.copy_(conv)
        self.recurrent_state.copy_(recurrent)


def _pair(x, merged, first, second, widths, name):
    if merged is not None:
        return _project(merged, x, name, sum(widths)).split(widths, dim=1)
    return (_project(first, x, name + " first", widths[0]),
            _project(second, x, name + " second", widths[1]))


def _recurrent(q, k, v, g, beta, state):
    outputs = []
    for qt, kt, vt, gt, bt in zip(q, k, v, g, beta):
        # Decay before reading the old value, then read the updated state with q.
        state = state * gt.exp()[:, None, None]
        delta = (vt - (kt[:, :, None] * state).sum(1)) * bt[:, None]
        state = state + kt[:, :, None] * delta[:, None, :]
        outputs.append((qt[:, :, None] * state).sum(1))
    return torch.stack(outputs), state


def _chunk(q, k, v, g, beta, state):
    """Solve the same delta recurrence in parallel over one unpadded chunk."""
    q, k, v, g, beta = (t.transpose(0, 1) for t in (q, k, v, g, beta))
    log_decay = g.cumsum(dim=1)
    # Decay from token j to token i. Mask future positions before exp to avoid overflow.
    decay = (log_decay[:, :, None] - log_decay[:, None, :]).tril().exp().tril()
    initial_decay = log_decay.exp().unsqueeze(-1)
    kb = k * beta.unsqueeze(-1)
    # Each delta subtracts the effects of all earlier deltas. The diagonal is one.
    lower = ((kb @ k.transpose(1, 2)) * decay).tril(-1)
    rhs = v * beta.unsqueeze(-1) - (kb @ state) * initial_decay
    delta = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
    out = (q @ state) * initial_decay + ((q @ k.transpose(1, 2)) * decay) @ delta
    state = (state * initial_decay[:, -1:, :]
             + (k * decay[:, -1, :, None]).transpose(1, 2) @ delta)
    return out.transpose(0, 1), state


def _resident_linear(resident, name, x):
    weight = resident.dense.get(name)
    if weight is not None:
        return F.linear(x, weight.float())
    # Only PackedBank imposes a 128-row limit. Keep the actual token count.
    if len(x) <= 128:
        return resident.bank.linear(name, x)
    return torch.cat([resident.bank.linear(name, part) for part in x.split(128)])


class Qwen4GDN:
    def __init__(self, *, conv_weight, dt_bias, ssm_a, ssm_norm_weight, proj_out,
                 proj_qkvz=None, proj_qkv=None, proj_z=None, proj_beta_alpha=None,
                 proj_beta=None, proj_alpha=None, num_k_heads=None, num_v_heads=None,
                 head_k_dim=None, head_v_dim=None, eps=1e-6, output_gate_type="sigmoid"):
        _check_eps(eps)
        _check_tensor(conv_weight, "conv_weight", 2)
        for name, tensor in (("dt_bias", dt_bias), ("ssm_a", ssm_a),
                             ("ssm_norm_weight", ssm_norm_weight)):
            _check_tensor(tensor, name, 1, conv_weight.device)
        self.conv_dim, self.conv_kernel_size = conv_weight.shape
        self.num_v_heads = len(dt_bias) if num_v_heads is None else num_v_heads
        self.head_v_dim = len(ssm_norm_weight) if head_v_dim is None else head_v_dim
        self.head_k_dim = self.head_v_dim if head_k_dim is None else head_k_dim
        if any(type(n) is not int or n <= 0 for n in
               (self.num_v_heads, self.head_k_dim, self.head_v_dim)):
            raise ValueError("Expected positive integer head dimensions")
        self.value_dim = self.num_v_heads * self.head_v_dim
        inferred, remainder = divmod(self.conv_dim - self.value_dim, 2 * self.head_k_dim)
        self.num_k_heads = inferred if num_k_heads is None else num_k_heads
        if (self.conv_kernel_size < 2 or type(self.num_k_heads) is not int
                or self.num_k_heads <= 0 or self.num_k_heads != inferred or remainder
                or self.num_v_heads % self.num_k_heads
                or dt_bias.shape != (self.num_v_heads,) or ssm_a.shape != dt_bias.shape
                or ssm_norm_weight.shape != (self.head_v_dim,)):
            raise ValueError("Inconsistent GDN head, convolution or weight dimensions")
        for merged, first, second in ((proj_qkvz, proj_qkv, proj_z),
                                      (proj_beta_alpha, proj_beta, proj_alpha)):
            if merged is None:
                if not callable(first) or not callable(second):
                    raise ValueError("Both separate projections are required")
            elif not callable(merged) or first is not None or second is not None:
                raise ValueError("Choose merged or separate projections")
        if not callable(proj_out):
            raise ValueError("proj_out must be callable")
        self.qkvz = (proj_qkvz, proj_qkv, proj_z)
        self.beta_alpha = (proj_beta_alpha, proj_beta, proj_alpha)
        self.proj_out = proj_out
        self.conv_weight = conv_weight.float()
        self.dt_bias = dt_bias.float()
        self.ssm_a = ssm_a.float()
        self.eps = eps
        self.output_gate_type = output_gate_type
        self.norm = RMSNormGated(self.head_v_dim, eps=eps, activation=output_gate_type)
        self.norm.weight = torch.nn.Parameter(ssm_norm_weight.float(), requires_grad=False)

    @classmethod
    def from_resident(cls, resident, layer, *, eps=1e-6):
        if type(layer) is not int or layer < 0:
            raise ValueError("Expected a nonnegative layer index")
        prefix = f"blk.{layer}."
        dense = resident.dense
        return cls(
            conv_weight=dense[prefix + "ssm_conv1d.weight"],
            dt_bias=dense[prefix + "ssm_dt.bias"],
            ssm_a=dense[prefix + "ssm_a"],
            ssm_norm_weight=dense[prefix + "ssm_norm.weight"],
            proj_qkvz=partial(_resident_linear, resident, prefix + "attn_qkv_gate.weight"),
            proj_beta_alpha=partial(_resident_linear, resident, prefix + "ssm_beta_alpha.weight"),
            proj_out=partial(_resident_linear, resident, prefix + "ssm_out.weight"),
            eps=eps,
        )

    def new_state(self):
        return GDNState.zeros(self.conv_dim, self.conv_kernel_size, self.num_v_heads,
                              self.head_k_dim, self.head_v_dim, self.conv_weight.device)

    def _convolve(self, qkv, history):
        window = torch.cat((history, qkv.T), dim=1)
        # Oldest tap first. Keep raw QKV, including old history for short calls.
        taps = window.unfold(1, self.conv_kernel_size, 1)
        conv = F.silu((taps * self.conv_weight[:, None, :]).sum(-1).T)
        return conv, window[:, 1 - self.conv_kernel_size:].contiguous()

    def _heads(self, conv):
        key_dim = self.num_k_heads * self.head_k_dim
        q, k, v = conv.split((key_dim, key_dim, self.value_dim), dim=1)
        # The layer-0 trace matches the existing GDN L2 convention (eps inside
        # sqrt) and whole-group repeat: V head h reads K head h % n_k.
        def normalize(t):
            t = t.reshape(-1, self.num_k_heads, self.head_k_dim)
            t = t * torch.rsqrt(t.square().sum(-1, keepdim=True) + self.eps)
            return t.repeat(1, self.num_v_heads // self.num_k_heads, 1)

        return (normalize(q) * self.head_k_dim ** -0.5, normalize(k),
                v.reshape(-1, self.num_v_heads, self.head_v_dim))

    @torch.no_grad()
    def forward(self, x, state, *, mode="auto", chunk_size=64):
        _check_tensor(x, "x", 2, self.conv_weight.device)
        if mode not in ("auto", "chunk", "recurrent") or type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("Invalid mode or chunk_size")
        if not isinstance(state, GDNState):
            raise TypeError("Expected GDNState")
        state._validate()
        if (state.conv_state.device != x.device
                or state.conv_state.shape != (self.conv_dim, self.conv_kernel_size - 1)
                or state.recurrent_state.shape != (self.num_v_heads, self.head_k_dim, self.head_v_dim)):
            raise ValueError("State does not match this GDN layer")
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            qkv, z = _pair(x, *self.qkvz, (self.conv_dim, self.value_dim), "qkvz")
            beta, alpha = _pair(x, *self.beta_alpha, (self.num_v_heads,) * 2, "beta_alpha")
            # ssm_a is already -exp(A_log) in GGUF.
            g = F.softplus(alpha + self.dt_bias) * self.ssm_a
            conv, history = self._convolve(qkv, state.conv_state)
            q, k, v = self._heads(conv)
            recurrent = state.recurrent_state
            beta = beta.sigmoid()
            if mode == "recurrent" or (mode == "auto" and len(x) == 1):
                out, recurrent = _recurrent(q, k, v, g, beta, recurrent)
            else:
                outputs = []
                for start in range(0, len(x), chunk_size):
                    part = slice(start, start + chunk_size)
                    out, recurrent = _chunk(q[part], k[part], v[part], g[part],
                                            beta[part], recurrent)
                    outputs.append(out)
                out = torch.cat(outputs)
            gated = self.norm(out, z.reshape_as(out))
            result = _project(self.proj_out, gated.flatten(1), "out", x.size(1))
        # Publish both buffers only after all projections and shape checks succeed.
        state.copy_from(GDNState(history, recurrent))
        return result

    __call__ = forward
