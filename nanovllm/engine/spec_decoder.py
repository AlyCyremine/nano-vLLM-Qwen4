from dataclasses import dataclass, field
import torch


@dataclass
class SpecStats:
    """Tracks acceptance rate and per-position draft statistics for MTP experiments."""

    num_speculative_tokens: int
    total_verify_steps: int = 0
    total_seq_steps: int = 0
    total_draft_tokens: int = 0
    total_accepted_tokens: int = 0
    total_emitted_tokens: int = 0
    per_pos_proposed: list[int] = field(default_factory=list)
    per_pos_accepted: list[int] = field(default_factory=list)

    def __post_init__(self):
        if not self.per_pos_proposed:
            self.per_pos_proposed = [0] * self.num_speculative_tokens
        if not self.per_pos_accepted:
            self.per_pos_accepted = [0] * self.num_speculative_tokens

    def record(self, accepted_counts: list[int], num_draft_per_seq: int) -> None:
        self.total_verify_steps += 1
        self.total_seq_steps += len(accepted_counts)
        self.total_draft_tokens += len(accepted_counts) * num_draft_per_seq
        for acc in accepted_counts:
            self.total_accepted_tokens += acc
            self.total_emitted_tokens += acc + 1
            for pos in range(num_draft_per_seq):
                if pos <= acc:
                    self.per_pos_proposed[pos] += 1
                if pos < acc:
                    self.per_pos_accepted[pos] += 1

    @property
    def overall_acceptance_rate(self) -> float:
        if self.total_draft_tokens == 0:
            return 0.0
        return self.total_accepted_tokens / self.total_draft_tokens

    @property
    def mean_tokens_per_step(self) -> float:
        if self.total_seq_steps == 0:
            return 0.0
        return self.total_emitted_tokens / self.total_seq_steps

    @property
    def conditional_acceptance_rates(self) -> list[float]:
        """Conditional acceptance rate alpha_i at position i given positions 0..i-1 accepted."""
        return [
            (a / p if p > 0 else 0.0)
            for a, p in zip(self.per_pos_accepted, self.per_pos_proposed)
        ]

    def to_dict(self) -> dict:
        return {
            "num_speculative_tokens": self.num_speculative_tokens,
            "total_verify_steps": self.total_verify_steps,
            "total_seq_steps": self.total_seq_steps,
            "total_draft_tokens": self.total_draft_tokens,
            "total_accepted_tokens": self.total_accepted_tokens,
            "total_emitted_tokens": self.total_emitted_tokens,
            "overall_acceptance_rate": round(self.overall_acceptance_rate, 4),
            "mean_tokens_per_step": round(self.mean_tokens_per_step, 4),
            "conditional_acceptance_rates": [round(r, 4) for r in self.conditional_acceptance_rates],
        }


def sample_with_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    return_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sample tokens from logits; optionally return float32 softmax probabilities."""
    greedy_mask = temperatures <= 1e-6
    if torch.all(greedy_mask) and not return_probs:
        return logits.argmax(dim=-1), None

    safe_temps = torch.where(greedy_mask, torch.ones_like(temperatures), temperatures)
    probs = torch.softmax(logits.float() / safe_temps.unsqueeze(dim=-1), dim=-1)

    if torch.all(greedy_mask):
        return logits.argmax(dim=-1), probs if return_probs else None

    sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
    if torch.any(greedy_mask):
        greedy_tokens = logits.argmax(dim=-1)
        tokens = torch.where(greedy_mask, greedy_tokens, sampled)
    else:
        tokens = sampled
    return tokens, (probs if return_probs else None)


def verify_draft_tokens(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None,
    temperatures: torch.Tensor,
) -> tuple[list[int], list[list[int]]]:
    """Lossless speculative verification (Greedy & Leviathan et al. 2023 Stochastic).

    Args:
        target_logits: [B, K + 1, V]
        draft_tokens:  [B, K] (int64)
        draft_probs:   [B, K, V] (float32) or None when all sequences are greedy
        temperatures:  [B] (float32)

    Returns:
        accepted_counts: list of length B, each in [0, K]
        emitted_tokens:  list of length B, each containing `accepted_counts[i] + 1` tokens
    """
    bs, k_plus_1, _ = target_logits.shape
    k = k_plus_1 - 1
    assert draft_tokens.shape == (bs, k)

    temps_list = temperatures.tolist()
    draft_list = draft_tokens.tolist()

    # Fast path when all sequences in the batch are greedy
    if all(t <= 1e-6 for t in temps_list):
        target_preds = target_logits.argmax(dim=-1).tolist()
        accepted_counts: list[int] = []
        emitted_tokens: list[list[int]] = []
        for i in range(bs):
            acc = 0
            out_i: list[int] = []
            for j in range(k):
                if target_preds[i][j] == draft_list[i][j]:
                    out_i.append(draft_list[i][j])
                    acc += 1
                else:
                    out_i.append(target_preds[i][j])
                    break
            else:
                out_i.append(target_preds[i][k])
            accepted_counts.append(acc)
            emitted_tokens.append(out_i)
        return accepted_counts, emitted_tokens

    # Mixed or stochastic lossless rejection sampling
    accepted_counts = []
    emitted_tokens = []
    device = target_logits.device

    for i in range(bs):
        temp = temps_list[i]
        if temp <= 1e-6:
            preds = target_logits[i].argmax(dim=-1).tolist()
            acc = 0
            out_i = []
            for j in range(k):
                if preds[j] == draft_list[i][j]:
                    out_i.append(draft_list[i][j])
                    acc += 1
                else:
                    out_i.append(preds[j])
                    break
            else:
                out_i.append(preds[k])
            accepted_counts.append(acc)
            emitted_tokens.append(out_i)
            continue

        assert draft_probs is not None, "draft_probs is required for stochastic speculative verification"
        p_all = torch.softmax(target_logits[i].float() / temp, dim=-1)  # [K + 1, V]
        q_all = draft_probs[i].float()  # [K, V]
        u_vals = torch.rand(k, device=device, dtype=torch.float32)

        acc = 0
        out_i = []
        rejected = False
        for j in range(k):
            d_tok = draft_list[i][j]
            p_d = p_all[j, d_tok]
            q_d = q_all[j, d_tok]
            # Accept with probability min(1, p(d) / q(d)) <=> u * q(d) <= p(d)
            if (u_vals[j] * q_d <= p_d).item():
                out_i.append(d_tok)
                acc += 1
            else:
                residual = torch.clamp(p_all[j] - q_all[j], min=0.0)
                res_sum = residual.sum()
                if (res_sum > 1e-12).item():
                    bonus = int(torch.multinomial(residual / res_sum, num_samples=1).item())
                else:
                    bonus = int(torch.multinomial(p_all[j], num_samples=1).item())
                out_i.append(bonus)
                rejected = True
                break

        if not rejected:
            bonus = int(torch.multinomial(p_all[k], num_samples=1).item())
            out_i.append(bonus)

        accepted_counts.append(acc)
        emitted_tokens.append(out_i)

    return accepted_counts, emitted_tokens
