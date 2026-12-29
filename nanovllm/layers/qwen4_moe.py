"""Qwen4 single-layer, batch-first inference. The host dispatches a whole route matrix."""
import torch
import torch.nn.functional as F


def route(x, router):
    logits = F.linear(x.float(), router.float())
    probabilities = torch.softmax(logits, dim=-1)
    scores, ids = torch.topk(probabilities, 8, dim=-1)
    return logits, ids.int(), scores / scores.sum(dim=-1, keepdim=True)


def shared(resident, layer, x):
    prefix = f"blk.{layer}.ffn_"
    gate = torch.sigmoid(x @ resident.dense[prefix+"gate_inp_shexp.weight"])
    y = resident.bank.linear(prefix+"gate_shexp.weight", x, prefix+"up_shexp.weight",
                             prefix+"down_shexp.weight")
    return gate, y * gate[:, None]


class Qwen4MoE:
    def __init__(self, resident, experts):
        self.resident = resident
        self.experts = experts
        self.layer = experts.namespace[1]
        self.router = resident.dense[f"blk.{self.layer}.ffn_gate_inp.weight"]

    @torch.inference_mode()
    def __call__(self, x, cancel=None):
        if (x.ndim != 2 or x.shape[1] != 2048 or not 1 <= len(x) <= 128
                or x.device != self.router.device or x.dtype != torch.float32 or not x.is_contiguous()):
            raise ValueError("Expected contiguous CUDA FP32 [1..128, 2048]")
        _, ids, prob = route(x, self.router)
        _, common = shared(self.resident, self.layer, x)
        y, stats = self.experts(x.cpu(), ids.cpu(), prob.cpu(), cancel)
        return common + y.to(x.device), stats
