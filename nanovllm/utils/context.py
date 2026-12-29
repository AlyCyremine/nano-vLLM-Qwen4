from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    # Hybrid linear-attention state metadata (None for pure full-attention models)
    state_slot_ids: torch.Tensor | None = None
    has_initial_state: torch.Tensor | None = None
    # Speculative decoding / Verify metadata
    return_all_logits: bool = False
    is_verify: bool = False
    num_verify_tokens: int = 0


_CONTEXT = Context()


def get_context() -> Context:
    return _CONTEXT


def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    state_slot_ids=None,
    has_initial_state=None,
    return_all_logits: bool = False,
    is_verify: bool = False,
    num_verify_tokens: int = 0,
):
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        slot_mapping,
        context_lens,
        block_tables,
        state_slot_ids,
        has_initial_state,
        return_all_logits,
        is_verify,
        num_verify_tokens,
    )


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
