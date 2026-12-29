"""Qwen4 hyper-connections for a single sequence, with FP32 stream arithmetic."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def _check_tensor(x, name, ndim, device=None):
    if not isinstance(x, torch.Tensor) or x.ndim != ndim or not all(x.shape):
        raise ValueError(f"{name} must be a nonempty {ndim}D tensor")
    if x.dtype not in (torch.float32, torch.bfloat16) or x.layout != torch.strided:
        raise ValueError(f"{name} must be a strided FP32 or BF16 tensor")
    if device is not None and x.device != device:
        raise ValueError(f"{name} must be on {device}")


def _check_eps(eps):
    if type(eps) not in (float, int) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")


def _project(proj, x, name, width=None):
    if not callable(proj):
        raise ValueError(f"{name} must be callable")
    x = x.contiguous()
    if type(proj) is nn.Linear and proj.weight.dtype != torch.float32:
        _check_tensor(proj.weight, name, 2, x.device)
        bias = proj.bias
        if bias is not None:
            _check_tensor(bias, name, 1, x.device)
        y = F.linear(x, proj.weight.float(), None if bias is None else bias.float())
    else:
        y = proj(x)
    _check_tensor(y, name, 2, x.device)
    if y.size(0) != x.size(0) or (width is not None and y.size(1) != width):
        raise ValueError(f"Unexpected {name} output shape: {tuple(y.shape)}")
    return y.float()


def hc_init(embed, hc_count=4):
    _check_tensor(embed, "embed", 2)
    if type(hc_count) is not int or hc_count <= 1:
        raise ValueError("hc_count must be an integer greater than one")
    return embed.float().unsqueeze(1).repeat(1, hc_count, 1)


def _mix(residual, w_norm, down, up, eps, *, merged=False, inject_proj=None):
    _check_tensor(residual, "residual", 3)
    _check_eps(eps)
    tokens, hc, dim = residual.shape
    if hc <= 1:
        raise ValueError("Expected multiple residual streams")
    if not isinstance(w_norm, torch.Tensor) or w_norm.shape not in ((hc, dim), (hc * dim,)):
        raise ValueError("Expected w_norm shaped [hc, D] or [hc * D]")
    _check_tensor(w_norm, "w_norm", w_norm.ndim, residual.device)

    with torch.autocast(residual.device.type, enabled=False):
        x = residual.float()
        # GGUF already folds 1 + gamma into w_norm. Reduce each stream independently.
        xn = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        xn = xn * w_norm.reshape(hc, dim).float()
        flat = xn.flatten(1)
        lo = _project(down, flat, "down") / hc
        inject = None
        if merged:
            if lo.size(1) <= hc:
                raise ValueError("down_inject must include a positive low rank")
            lo, inject = lo.split((lo.size(1) - hc, hc), dim=1)
        elif inject_proj is not None:
            inject = _project(inject_proj, flat, "inject", hc) / hc
        gate = _project(up, F.silu(lo), "up", hc * dim).reshape(tokens, hc, dim)
        return (xn * gate.sigmoid()).mean(1), inject


def hc_mix(residual, w_norm, proj_down_inject, proj_up, *, eps=1e-6):
    """Return the mixed stream and raw, scaled injection logits."""
    return _mix(residual, w_norm, proj_down_inject, proj_up, eps, merged=True)


def hc_head_mix(residual, w_norm, proj_down, proj_up, *, eps=1e-6):
    return _mix(residual, w_norm, proj_down, proj_up, eps)[0]


def hc_combine(residual, block_out, inject):
    _check_tensor(residual, "residual", 3)
    _check_tensor(block_out, "block_out", 2, residual.device)
    _check_tensor(inject, "inject", 2, residual.device)
    tokens, hc, dim = residual.shape
    if hc <= 1 or block_out.shape != (tokens, dim) or inject.shape != (tokens, hc):
        raise ValueError("Expected residual [T, hc, D], block_out [T, D], inject [T, hc]")
    scale = 2 * inject.float().sigmoid()
    return residual.float() + block_out.float()[:, None, :] * scale[:, :, None]


class HyperConnection:
    def __init__(self, w_norm, proj_down_inject=None, proj_up=None, *,
                 proj_down=None, proj_inject=None, eps=1e-6):
        _check_eps(eps)
        if proj_down_inject is not None:
            if proj_down is not None or proj_inject is not None:
                raise ValueError("Choose merged or separate HC projections")
            proj_down = proj_down_inject
        elif not callable(proj_inject):
            raise ValueError("Separate HC projections require proj_inject")
        if not callable(proj_down) or not callable(proj_up):
            raise ValueError("HC down and up projections must be callable")
        self.w_norm = w_norm
        self.down = proj_down
        self.up = proj_up
        self.inject = proj_inject
        self.eps = eps

    def mix(self, residual):
        return _mix(residual, self.w_norm, self.down, self.up, self.eps,
                    merged=self.inject is None, inject_proj=self.inject)

    __call__ = mix
    combine = staticmethod(hc_combine)
