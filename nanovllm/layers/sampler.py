import torch
from torch import nn


class Sampler(nn.Module):

    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        greedy_mask = temperatures <= 1e-6
        if torch.all(greedy_mask):
            return logits.argmax(dim=-1)
        safe_temps = torch.where(greedy_mask, torch.ones_like(temperatures), temperatures)
        scaled = logits.float().div(safe_temps.unsqueeze(dim=1))
        probs = torch.softmax(scaled, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        if torch.any(greedy_mask):
            greedy_tokens = logits.argmax(dim=-1)
            return torch.where(greedy_mask, greedy_tokens, sample_tokens)
        return sample_tokens
