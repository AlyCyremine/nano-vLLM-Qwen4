"""Single-sequence Qwen4 text inference over resident GGUF weights."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter

import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.layers.hyper_connection import HyperConnection, hc_combine, hc_head_mix, hc_init
from nanovllm.layers.ple import PLEState, Qwen4PLE
from nanovllm.layers.qsa import QSAState, Qwen4QSA
from nanovllm.layers.qwen4_gdn import GDNState, Qwen4GDN
from nanovllm.layers.qwen4_moe import Qwen4MoE
from nanovllm.models.qwen4_unit import Qwen4Block, _check_cancel, _routed_moe
from nanovllm.qwen4_config import Qwen4Spec
from nanovllm.weights.grouped import ExpertLayer


@dataclass
class Qwen4FullState:
    gdn: dict[int, GDNState]
    ple: dict[int, PLEState]
    qsa: dict[int, QSAState]
    seq_len: int = 0
    _busy: bool = field(default=False, init=False, repr=False, compare=False)
    _version: int = field(default=0, init=False, repr=False, compare=False)

    def _check_idle(self):
        if self._busy:
            raise RuntimeError("Qwen4 state slot is busy")

    @contextmanager
    def _acquire(self):
        self._check_idle()
        self._busy = True
        try:
            yield
        finally:
            self._busy = False

    def _bump(self):
        self._version += 1

    def reset(self):
        self._check_idle()
        self._bump()
        self.seq_len = 0
        with torch.inference_mode():
            for group in (self.gdn, self.ple, self.qsa):
                for layer in group.values():
                    layer.reset()

    def clone(self):
        # Mutable state can outlive the inference context that created it.
        with torch.inference_mode(False), torch.no_grad():
            return Qwen4FullState(
                {i: s.clone() for i, s in self.gdn.items()},
                {i: s.clone() for i, s in self.ple.items()},
                {i: s.clone() for i, s in self.qsa.items()},
                self.seq_len,
            )

    def _publish(self, work):
        work._busy = self._busy
        work._version = self._version
        work._bump()
        self.__dict__ = work.__dict__

    def copy_from(self, other):
        self._check_idle()
        if (not isinstance(other, Qwen4FullState) or type(other.seq_len) is not int
                or other.seq_len < 0 or any(
                    s.seq_len != other.seq_len or other.seq_len > s.cfg.max_seq_len
                    for s in other.qsa.values())):
            raise ValueError("Invalid source state")
        for target, source in ((self.gdn, other.gdn), (self.ple, other.ple), (self.qsa, other.qsa)):
            if target.keys() != source.keys():
                raise ValueError("Incompatible layer indices")
            for i, layer in target.items():
                peer = source[i]
                if type(layer) is not type(peer) or (isinstance(layer, QSAState) and layer.cfg != peer.cfg):
                    raise ValueError("Incompatible layer state")
                for name, tensor in vars(layer).items():
                    if isinstance(tensor, torch.Tensor):
                        value = getattr(peer, name)
                        if (tensor.shape != value.shape or tensor.dtype != value.dtype
                                or tensor.device != value.device):
                            raise ValueError("Incompatible state tensors")
        self._publish(other.clone())


def _token_ids(values):
    ids = torch.as_tensor(values)
    if (ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64)
            or not len(ids) or (ids < 0).any()):
        raise ValueError("Expected a nonempty sequence of nonnegative integer token IDs")
    return ids


def _check_chunk(size):
    if type(size) is not int or not 1 <= size <= 128:
        raise ValueError("Chunk size must be an integer in 1..128")


def _forced_step(scores, target):
    if target >= scores.numel():
        raise ValueError("Forced token outside logits vocabulary")
    values, indices = scores.topk(min(10, scores.numel()))
    score = scores[target]
    return dict(token=target, rank=1 + int((scores > score).sum()),
                gap=float(values[0] - score), logit=float(score),
                top10=list(zip(indices.tolist(), values.tolist())))


class Qwen4TextModel(nn.Module):
    def __init__(self, embed_fn, hc_count, blocks, head_mix_fn, lm_head_fn, *, ple_indices=(1,)):
        super().__init__()
        self.blocks = tuple(blocks)
        if not self.blocks or len(self.blocks) % 4:
            raise ValueError("Expected a positive multiple of four blocks")
        if type(hc_count) is not int or hc_count < 2:
            raise ValueError("Expected multiple HC streams")
        if not all(callable(fn) for fn in (embed_fn, head_mix_fn, lm_head_fn)):
            raise ValueError("Expected callable embedding and output projections")
        self.ple_indices = tuple(ple_indices)
        actual = tuple(i for i, block in enumerate(self.blocks) if block.ple is not None)
        if actual != self.ple_indices:
            raise ValueError("PLE indices must match the blocks")
        for i, block in enumerate(self.blocks):
            expected = Qwen4QSA if i % 4 == 3 else Qwen4GDN
            if not isinstance(block.mixer, expected):
                raise ValueError(f"Expected {expected.__name__} at blk.{i}")
            if block.ple is not None and block.ple.cfg.hc_count != hc_count:
                raise ValueError("Inconsistent PLE stream count")
        self.hc_count = hc_count
        self.embed_fn = embed_fn
        self.head_mix_fn = head_mix_fn
        self.lm_head_fn = lm_head_fn
        self._handles = ExitStack()
        self._store = None
        self._closed = False

    @classmethod
    def from_resident(cls, store, resident, cpu_backend, spec, *, max_seq_len=1024,
                      kv_dtype=torch.float16):
        expected = Qwen4Spec(("GDN", "GDN", "GDN", "QSA") * 10, 256, 8, 512, (2,))
        if spec != expected or spec.ple_indices != (1,):
            raise ValueError("Expected Qwen4 40-layer topology with PLE at blk.1 and Top-8 of 256")
        ple = Qwen4PLE.from_resident(store, resident, layer=1)

        def embed(ids):
            raw = store.lookup("token_embd.weight", ids.tolist())
            rows = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
            return rows.reshape(len(ids), -1).to(device=ple.device, dtype=torch.float32)

        def connection(prefix):
            def project(name, x):
                return resident.bank.linear(prefix + name + ".weight", x.contiguous())

            return HyperConnection(resident.dense[prefix + "norm.weight"],
                                   partial(project, "down_inject"), partial(project, "up"))

        def head_mix(hidden):
            dense = resident.dense
            return hc_head_mix(hidden, dense["output_hc_norm.weight"],
                               lambda x: F.linear(x, dense["output_hc_down.weight"].float()),
                               lambda x: F.linear(x, dense["output_hc_up.weight"].float()))

        def lm_head(result_norm):
            return resident.bank.linear("output.weight", result_norm.contiguous())

        blocks = []
        with ExitStack() as handles:
            for i, kind in enumerate(spec.layers):
                prefix = f"blk.{i}.hc_"
                experts = handles.enter_context(ExpertLayer(store, cpu_backend, i, budget=0))
                if kind == "QSA":
                    mixer = Qwen4QSA.from_resident(resident, layer=i, max_seq_len=max_seq_len,
                                                  kv_dtype=kv_dtype)
                else:
                    mixer = Qwen4GDN.from_resident(resident, i)
                blocks.append(Qwen4Block(connection(prefix + "attn_"), mixer,
                                         connection(prefix + "ffn_"), Qwen4MoE(resident, experts),
                                         ple if i in spec.ple_indices else None))
            model = cls(embed, ple.cfg.hc_count, blocks, head_mix, lm_head, ple_indices=spec.ple_indices)
            model._store = store
            model._handles = handles.pop_all()
            return model

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._closed = True
        self.blocks = ()
        self.embed_fn = self.head_mix_fn = self.lm_head_fn = None
        self._store = None
        self._handles.close()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Qwen4 model is closed")

    def new_state(self, device=None):
        self._check_open()
        target = self.blocks[3].mixer.attn_q_norm.device
        if device is not None:
            requested = torch.device(device)
            if requested.type == "cuda" and requested.index is None:
                requested = torch.device("cuda", torch.cuda.current_device())
            if requested != target:
                raise ValueError("State device must match the model weights")
        with torch.inference_mode(False), torch.no_grad():
            gdn, ple, qsa = {}, {}, {}
            for i, block in enumerate(self.blocks):
                if block.ple is not None:
                    if block.ple.device != target:
                        raise ValueError("Inconsistent PLE device")
                    ple[i] = PLEState.zeros(block.ple.cfg, target)
                if i % 4 == 3:
                    if block.mixer.attn_q_norm.device != target:
                        raise ValueError("Inconsistent QSA device")
                    qsa[i] = QSAState.zeros(block.mixer.cfg, target)
                else:
                    gdn[i] = block.mixer.new_state()
                    if gdn[i].conv_state.device != target:
                        raise ValueError("Inconsistent GDN device")
            return Qwen4FullState(gdn, ple, qsa)

    def _validate_state(self, state, count):
        self._check_open()
        if isinstance(state, Qwen4FullState):
            state._check_idle()
        if (not isinstance(state, Qwen4FullState) or type(state.seq_len) is not int
                or state.seq_len < 0 or state.ple.keys() != set(self.ple_indices)
                or state.qsa.keys() != set(range(3, len(self.blocks), 4))
                or state.gdn.keys() != {i for i in range(len(self.blocks)) if i % 4 != 3}):
            raise ValueError("Invalid Qwen4 state")
        for i, qsa in state.qsa.items():
            if (qsa.cfg != self.blocks[i].mixer.cfg or qsa.seq_len != state.seq_len
                    or state.seq_len + count > qsa.cfg.max_seq_len):
                raise ValueError("Inconsistent or excessive sequence length")

    def _counters(self):
        if self._store is None:
            return 0, 0
        return self._store.ple_reads, self._store.read_bytes

    def _run(self, ids, work, *, prefill_chunk, compute_logits=True, all_logits=False,
             cancel=None, record_nodes=False, profile=False, gdn_mode="auto", chunk_size=64):
        """Advance a private state. The caller publishes only after the entire request succeeds."""
        device = work.qsa[3].k_cache.device
        nodes = {}
        timings = dict(embed_ms=0., ple_ms=0., hc_ms=0., gdn_ms=0., qsa_ms=0.,
                       moe_ms=0., head_mix_ms=0., lm_head_ms=0., moe_stats=[])

        def clock():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return perf_counter()

        def measure(key, fn, *args, **kwargs):
            if not profile:
                return fn(*args, **kwargs)
            start = clock()
            result = fn(*args, **kwargs)
            timings[key] += (clock() - start) * 1000
            return result

        def record(name, value):
            if record_nodes:
                nodes.setdefault(name, []).append(value)

        reads, size = self._counters()
        start = clock() if profile else None
        for offset in range(0, len(ids), prefill_chunk):
            _check_cancel(cancel)
            chunk = ids[offset:offset + prefill_chunk]
            embed = measure("embed_ms", self.embed_fn, chunk)
            if embed.shape != (len(chunk), work.qsa[3].cfg.hidden_size) or embed.device != device:
                raise ValueError("Invalid embedding shape or device")
            hidden = measure("hc_ms", hc_init, embed, self.hc_count)
            for i, block in enumerate(self.blocks):
                _check_cancel(cancel)
                if block.ple is not None:
                    hidden = measure("ple_ms", block.ple.forward, chunk, hidden, work.ple[i])
                x, inject = measure("hc_ms", block.hc_attn.mix, hidden)
                if i in work.gdn:
                    y = measure("gdn_ms", block.mixer.forward, x, work.gdn[i],
                                mode=gdn_mode, chunk_size=chunk_size)
                else:
                    y = measure("qsa_ms", block.mixer.forward, x, work.qsa[i])
                hidden = measure("hc_ms", hc_combine, hidden, y, inject)
                x, inject = measure("hc_ms", block.hc_ffn.mix, hidden)
                _check_cancel(cancel)
                if record_nodes and isinstance(block.moe, Qwen4MoE):
                    y, stats, selection, router = measure(
                        "moe_ms", _routed_moe, block.moe, x.contiguous(), None, cancel)
                    record(f"router_logits-{i}", router)
                    record(f"route_ids-{i}", selection[0])
                    record(f"route_prob-{i}", selection[1])
                else:
                    y, stats = measure("moe_ms", block.moe, x.contiguous(), cancel=cancel)
                if profile:
                    timings["moe_stats"].append(stats)
                hidden = measure("hc_ms", hc_combine, hidden, y, inject)
                record(f"l_last-{i}", hidden)
            work.seq_len += len(chunk)
            if (any(s.seq_len != work.seq_len for s in work.qsa.values())
                    or not torch.isfinite(hidden).all()):
                raise ValueError("Invalid Qwen4 backbone result")

        result = hidden
        if compute_logits:
            _check_cancel(cancel)
            selected = hidden if all_logits else hidden[-1:]
            norm = measure("head_mix_ms", self.head_mix_fn, selected)
            if norm.shape != (len(selected), hidden.size(-1)) or not torch.isfinite(norm).all():
                raise ValueError("Invalid result_norm")
            result = measure("lm_head_ms", self.lm_head_fn, norm)
            if (result.ndim != 2 or result.size(0) != len(selected) or not result.size(1)
                    or not torch.isfinite(result).all()):
                raise ValueError("Invalid logits")
            record("result_norm", norm)
            record("logits", result)
        outputs = [result]
        if record_nodes:
            outputs.append({name: items[0] if len(items) == 1 else torch.cat(items)
                            for name, items in nodes.items()})
        if profile:
            end_reads, end_size = self._counters()
            timings.update(ple_reads=end_reads - reads, read_bytes=end_size - size,
                           total_ms=(clock() - start) * 1000)
            outputs.append(timings)
        _check_cancel(cancel)
        return tuple(outputs) if len(outputs) > 1 else result

    @torch.no_grad()
    def forward_chunk(self, token_ids, state, *, compute_logits=True, all_logits=False,
                      cancel=None, record_nodes=False, profile=False, gdn_mode="auto", chunk_size=64):
        """Return logits [1,V] or [T,V], or residual [T,HC,D] when logits are disabled.

        Optional nodes and profile follow the tensor in that order.
        """
        ids = _token_ids(token_ids)
        _check_chunk(len(ids))
        self._validate_state(state, len(ids))
        with state._acquire():
            _check_cancel(cancel)
            work = state.clone()
            result = self._run(ids, work, prefill_chunk=len(ids), compute_logits=compute_logits,
                               all_logits=all_logits, cancel=cancel, record_nodes=record_nodes,
                               profile=profile, gdn_mode=gdn_mode, chunk_size=chunk_size)
            state._publish(work)
        return result

    @torch.no_grad()
    def prefill(self, token_ids, state, *, prefill_chunk=128, cancel=None,
                record_nodes=False, profile=False):
        """Return last-position logits and optional prompt-wide nodes and aggregate profile."""
        _check_chunk(prefill_chunk)
        ids = _token_ids(token_ids)
        self._validate_state(state, len(ids))
        with state._acquire():
            _check_cancel(cancel)
            work = state.clone()
            result = self._run(ids, work, prefill_chunk=prefill_chunk, cancel=cancel,
                               record_nodes=record_nodes, profile=profile)
            state._publish(work)
        return result

    @torch.no_grad()
    def generate(self, prompt_ids, state, *, max_new_tokens=64, max_context=1024,
                 prefill_chunk=128, stop_token_ids=(248046, 248044), ignore_eos=False,
                 cancel=None, on_token=None, profile=False, forced_tokens=None):
        """Generate from the current prefix. The final emitted token is pending as the next input."""
        _check_chunk(prefill_chunk)
        ids = _token_ids(prompt_ids)
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected nonnegative max_new_tokens")
        if type(max_context) is not int or len(ids) >= max_context:
            raise ValueError("Prompt must be shorter than max_context")
        self._validate_state(state, len(ids))
        capacity = min(max_context, *(s.cfg.max_seq_len for s in state.qsa.values()))
        remaining = capacity - state.seq_len - len(ids)
        if remaining <= 0:
            raise ValueError("No context space after prompt")
        forced = list(forced_tokens) if forced_tokens is not None else None
        if forced:
            forced = _token_ids(forced).tolist()
        stops = set(stop_token_ids)
        limit = min(remaining, max_new_tokens)
        reason = "max_context" if remaining < max_new_tokens else "max_new_tokens"
        if forced is not None and len(forced) < limit:
            limit = len(forced)
            reason = "forced_tokens"
        result = dict(tokens=[], stop_reason=reason, early_eos=False, prefill_ms=0.,
                      first_token_ms=0., decode_step_ms=[], decode_tok_s=0.,
                      ple_reads=0, read_bytes=0, forced_trace=[])
        if profile:
            result["profile"] = []
        if not limit:
            return result

        with state._acquire():
            _check_cancel(cancel)
            reads, size = self._counters()
            started = perf_counter()
            work = state.clone()
            step_start = started
            for step in range(limit):
                output = self._run(ids, work, prefill_chunk=prefill_chunk, cancel=cancel, profile=profile)
                if profile:
                    logits, timings = output
                    result["profile"].append(timings)
                else:
                    logits = output
                scores = logits[0]
                if step == 0:
                    result["prefill_ms"] = (perf_counter() - started) * 1000
                if forced is None:
                    token = scores.argmax().item()
                else:
                    token = forced[step]
                    result["forced_trace"].append(_forced_step(scores, token))
                elapsed = (perf_counter() - step_start) * 1000
                if step == 0:
                    result["first_token_ms"] = elapsed
                else:
                    result["decode_step_ms"].append(elapsed)
                _check_cancel(cancel)
                result["tokens"].append(token)
                if on_token is not None:
                    on_token(token)
                if not ignore_eos and token in stops:
                    result["stop_reason"] = "eos"
                    result["early_eos"] = step + 1 < limit
                    break
                ids = torch.tensor([token], dtype=torch.int64)
                step_start = perf_counter()

            steps = result["decode_step_ms"]
            if steps:
                result["decode_tok_s"] = 1000 * len(steps) / sum(steps)
            end_reads, end_size = self._counters()
            result.update(ple_reads=end_reads - reads, read_bytes=end_size - size)
            _check_cancel(cancel)
            state._publish(work)
        return result
