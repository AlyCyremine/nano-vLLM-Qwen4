"""Single-sequence Qwen4 inference with fused Q6 GDN and MoE layers."""
from contextlib import ExitStack, contextmanager
from functools import partial
from inspect import Parameter, signature
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from nanovllm.engine.memory_plan import MIB
from nanovllm.layers.hyper_connection import hc_init
from nanovllm.layers.ple import PLEState, Qwen4PLE
from nanovllm.layers.qsa import QSAConfig, QSAState, Qwen4QSA
from nanovllm.layers.qwen4_gdn import GDNState
from nanovllm.models.qwen4_moe import Qwen4FullState, _forced_step, _token_ids
from nanovllm.models.qwen4_unit import _check_cancel
from nanovllm.qwen4_config import Qwen4Spec
from nanovllm.weights.q6_bridge import Q6Backend, Q6ExpertLayer, Q6PackedBank, Q6Resident


_TOPOLOGY = Qwen4Spec(("GDN", "GDN", "GDN", "QSA") * 10, 256, 8, 512, (2,))
_GDN = tuple(i for i, kind in enumerate(_TOPOLOGY.layers) if kind == "GDN")
_QSA = tuple(i for i, kind in enumerate(_TOPOLOGY.layers) if kind == "QSA")


_FAST_KEYWORDS = {
    "gdn_moe_layer": ("out", "return_stats"),
    "qsa_post_moe_layer": ("out", "return_stats"),
    "hc_mix": ("mixed", "inject"),
    "head_logits": ("out",),
}
_NATIVE_METHODS = {name: getattr(Q6PackedBank, name) for name in _FAST_KEYWORDS}
_NATIVE_QSA_FORWARD = Qwen4QSA.forward


def _can_dispatch(bank):
    # A spec'd Mock can spoof __class__. E2 and S0 install instance wrappers
    # that consume stats, so keep their original call contract until unpatched.
    cls = type(bank)
    if not issubclass(cls, Q6PackedBank) or getattr(bank, "_handoff_enabled", False):
        return False
    tensors = getattr(bank, "ts", None)
    if not tensors or "output.weight" not in tensors or not vars(bank).keys().isdisjoint(_FAST_KEYWORDS):
        return False
    for name, native in _NATIVE_METHODS.items():
        method = getattr(cls, name)
        if method is native:
            continue
        if cls is Q6PackedBank or hasattr(method, "__wrapped__"):
            return False
        # Only opt subclasses in when they explicitly implement the new keywords.
        try:
            params = signature(method).parameters
        except (TypeError, ValueError):
            return False
        for key in _FAST_KEYWORDS[name]:
            if key not in params or params[key].kind not in (Parameter.KEYWORD_ONLY,
                                                              Parameter.POSITIONAL_OR_KEYWORD):
                return False
    return True


def _check_chunk(size):
    if type(size) is not int or not 1 <= size <= 256:
        raise ValueError("Chunk size must be an integer in 1..256")


def _expert_budgets(store, policy, cache_mib):
    if type(cache_mib) is not int:
        raise ValueError("Expected an integer cache_mib")
    if policy == "static-b":
        if cache_mib != 0:
            raise ValueError("static-b requires cache_mib=0")
        return {}
    if policy not in ("static-gpu-layers", "dynamic-cache"):
        raise ValueError("Unsupported Q6 expert policy")
    if not 0 < cache_mib <= 2048:
        raise ValueError("GPU experts require cache_mib in 1..2048")

    remaining = cache_mib * MIB
    per_layer = remaining // 40
    budgets = {}
    for i in range(40):
        stride = sum(store.tensors[f"blk.{i}.ffn_{part}_exps.weight"].expert_stride
                     for part in ("gate", "up", "down"))
        if policy == "dynamic-cache":
            if per_layer < 8 * stride:
                raise ValueError(f"dynamic-cache requires at least 8 experts per layer (blk.{i})")
            budgets[i] = min(per_layer, 256 * stride)
        elif remaining >= 256 * stride:
            budgets[i] = 256 * stride
            remaining -= budgets[i]
    if not budgets:
        raise ValueError("static-gpu-layers budget cannot fit one full expert layer")
    return budgets


class _Profile:
    """Queue event pairs on the inference stream and resolve them after the final check."""
    def __init__(self, stream):
        self.stream = stream
        self.events = []
        self.stats = []
        self.started = perf_counter()

    def measure(self, key, fn, *args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(self.stream)
        value = fn(*args, **kwargs)
        end.record(self.stream)
        self.events.append((key, start, end))
        return value

    def finish(self, ple_reads, read_bytes):
        timings = dict(embed_ms=0., ple_ms=0., gdn_moe_ms=0., qsa_hc_ms=0.,
                       qsa_attn_ms=0., qsa_post_moe_ms=0., head_ms=0.,
                       total_ms=(perf_counter() - self.started) * 1000,
                       moe_stats=self.stats, ple_reads=ple_reads, read_bytes=read_bytes)
        for key, start, end in self.events:
            timings[key] += start.elapsed_time(end)
        return timings


class PrefixReuseSession:
    """Own one recurrent slot. Only exact extensions can advance it in place."""

    def __init__(self, model, state=None):
        self.model = model
        self.state = model.new_state() if state is None else state
        self.committed_ids: tuple[int, ...] = ()
        self._bind_state()
        self._bound_fingerprint = self._fingerprint()
        self.hits = self.misses = self.resets = 0
        self.reused_tokens = self.prefilled_tokens = 0

    def _fingerprint(self):
        model = self.model
        slots = tuple((i, s.cfg.max_seq_len, s.cfg.kv_dtype)
                      for i, s in sorted(self.state.qsa.items()))
        return id(model), model.fast_qsa, model.sparse_decode, model.chunked_attn, slots

    def reset(self):
        self.state._check_idle()
        self.committed_ids = ()
        self._bound_version = None
        self.state._bump()
        # Rollback clears touched rows, so discard the old active range first.
        old = max((self.state.seq_len, *(s.seq_len for s in self.state.qsa.values())), default=0)
        with torch.inference_mode():
            if old > 0:
                for s in self.state.qsa.values():
                    s.k_cache[:old].zero_()
                    s.v_cache[:old].zero_()
                    s.indexer_k_pooled[:old // s.cfg.compress_ratio].zero_()
                    if s.cfg.compact_index_raw:
                        s.indexer_k_raw.zero_()
                    else:
                        s.indexer_k_raw[:old].zero_()
            self.state.reset()
        fingerprint = self._fingerprint()
        self._bind_state()
        self._bound_fingerprint = fingerprint
        self.resets += 1

    def _bind_state(self):
        self._bound_state_id = id(self.state)
        self._bound_version = self.state._version

    def _aligned(self, n):
        if id(self.state) != self._bound_state_id or self.state._version != self._bound_version:
            return False
        return self.state.seq_len == n and all(s.seq_len == n for s in self.state.qsa.values())

    def _miss_reason(self, full, limit):
        n = len(self.committed_ids)
        if not self._aligned(n):
            return "state_desync"
        if self._fingerprint() != self._bound_fingerprint:
            return "config_changed"
        if not n:
            return "empty"
        if len(full) <= n:
            return "not_extended"
        if full[:n] != self.committed_ids:
            return "mismatch"
        slots = self.state.qsa.values()
        if (any(not s._index_valid for s in slots)
                and len(full) + limit > min(s.cfg.indexer_top_k for s in slots)):
            return "index_invalid"
        return None

    def _execute(self, ids, limit, **kwargs):
        self.state._check_idle()
        full = tuple(ids.tolist())
        prefill_only = limit is None
        reason = self._miss_reason(full, 0 if prefill_only else limit)
        _check_cancel(kwargs.get("cancel"))
        if reason is not None:
            self.reset()
        # A miss discarded the previous recurrence before the model transaction.
        previous = self.committed_ids
        n = len(previous)
        fed = ids[n:]
        try:
            if prefill_only:
                result = self.model.prefill(fed, self.state, **kwargs)
                self.committed_ids = full
            else:
                result = self.model.generate(fed, self.state, **kwargs)
                if result["tokens"]:
                    # The final emitted token has not been fed back yet.
                    self.committed_ids = full + tuple(result["tokens"][:-1])
        except BaseException:
            if self._aligned(n):
                self.committed_ids = previous
            else:
                self.reset()
            raise
        self._bind_state()
        if not self._aligned(len(self.committed_ids)):
            self.reset()
            raise RuntimeError("Committed prefix and Qwen4 state lengths disagree")
        count = len(fed) if prefill_only or result["tokens"] else 0
        self.hits += int(reason is None)
        self.misses += int(reason is not None)
        self.reused_tokens += n
        self.prefilled_tokens += count
        if not prefill_only:
            result.update(prefix_reused=reason is None, reused_tokens=n,
                          prefilled_tokens=count, prefix_miss_reason=reason)
        return result

    def prefill(self, full_prompt_ids, *, prefill_chunk=128, cancel=None,
                record_nodes=False, profile=False):
        _check_chunk(prefill_chunk)
        ids = _token_ids(full_prompt_ids).long()
        if len(ids) > min(s.cfg.max_seq_len for s in self.state.qsa.values()):
            raise ValueError("Prompt exceeds slot capacity")
        return self._execute(ids, None, prefill_chunk=prefill_chunk, cancel=cancel,
                             record_nodes=record_nodes, profile=profile)

    def generate(self, full_prompt_ids, *, max_new_tokens=64, max_context=None,
                 prefill_chunk=128, stop_token_ids=(248046, 248044), ignore_eos=False,
                 cancel=None, on_token=None, profile=False, forced_tokens=None):
        _check_chunk(prefill_chunk)
        ids = _token_ids(full_prompt_ids).long()
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected nonnegative max_new_tokens")
        slot = min(s.cfg.max_seq_len for s in self.state.qsa.values())
        if max_context is None:
            max_context = slot
        if type(max_context) is not int or len(ids) >= max_context:
            raise ValueError("Prompt must be shorter than max_context")
        remaining = min(slot, max_context) - len(ids)
        if remaining <= 0:
            raise ValueError("No context space after prompt")
        limit = min(remaining, max_new_tokens)
        if forced_tokens is not None:
            forced_tokens = list(forced_tokens)
            if forced_tokens:
                forced_tokens = _token_ids(forced_tokens).tolist()
            limit = min(limit, len(forced_tokens))
        return self._execute(ids, limit, max_new_tokens=max_new_tokens, max_context=max_context,
                             prefill_chunk=prefill_chunk, stop_token_ids=stop_token_ids,
                             ignore_eos=ignore_eos, cancel=cancel, on_token=on_token,
                             profile=profile, forced_tokens=forced_tokens)


class Qwen4Q6Model(nn.Module):
    def __init__(self, store, bank, ple, qsa, expert_policy, fast_qsa, fast_dispatch: bool = True):
        super().__init__()
        self._store = store
        self.bank = bank
        self.ple = ple
        self.qsa = qsa
        self.fast_qsa = fast_qsa
        self.fused_finite_argmax = False
        self._q9_ops = None
        self.qsa_cuda_graph = True
        self.qsa_cuda_graph_full = False
        self._cuda_graph_pool = self._cuda_graph_stream = None
        self.fast_dispatch = fast_dispatch
        self.sparse_decode = True
        self.chunked_attn = True
        self.pooled_view = True
        self.fixed_sparse_decode = True
        self.chunked_skip_empty = True
        self._expert_policy = expert_policy
        self.experts = {}
        self._handles = ExitStack()
        self._gpu_layers = ()
        self._gpu_expert_bytes = 0
        self._expert_slots = {}

    @property
    def fused_finite_argmax(self):
        return self._fused_finite_argmax

    @fused_finite_argmax.setter
    def fused_finite_argmax(self, value):
        if type(value) is not bool:
            raise ValueError("Expected boolean fused_finite_argmax")
        self._fused_finite_argmax = value

    def _token_selector(self):
        if self._q9_ops is None:
            from nanovllm.weights.q9_ops import load_q9_ops
            path = getattr(self.bank, "dll_path", None) or self.bank.backend.lib._name
            self._q9_ops = load_q9_ops(dll_dir=Path(path).parent)
        n = self.bank.ts["output.weight"].dims[1]
        device = self.bank.backend.device
        size = self._q9_ops.workspace_bytes(n)
        return partial(self._q9_ops.finite_argmax_token,
                       workspace=torch.empty(size, dtype=torch.uint8, device=device),
                       out_dev=torch.empty(2, dtype=torch.int64, device=device),
                       out_cpu=torch.empty(2, dtype=torch.int64, device="cpu", pin_memory=True))

    @property
    def qsa_cuda_graph(self):
        return self._qsa_cuda_graph

    @qsa_cuda_graph.setter
    def qsa_cuda_graph(self, value):
        if type(value) is not bool:
            raise ValueError("Expected boolean QSA options")
        self._qsa_cuda_graph = value

    @property
    def qsa_cuda_graph_full(self):
        return self._qsa_cuda_graph_full

    @qsa_cuda_graph_full.setter
    def qsa_cuda_graph_full(self, value):
        if type(value) is not bool:
            raise ValueError("Expected boolean QSA options")
        self._qsa_cuda_graph_full = value

    @property
    def pooled_view(self):
        return self._pooled_view

    @pooled_view.setter
    def pooled_view(self, value):
        if type(value) is not bool:
            raise TypeError("Expected bool pooled_view")
        self._pooled_view = value

    @property
    def fixed_sparse_decode(self):
        return self._fixed_sparse_decode

    @fixed_sparse_decode.setter
    def fixed_sparse_decode(self, value):
        if type(value) is not bool:
            raise TypeError("Expected bool fixed_sparse_decode")
        self._fixed_sparse_decode = value

    @property
    def chunked_skip_empty(self):
        return self._chunked_skip_empty

    @chunked_skip_empty.setter
    def chunked_skip_empty(self, value):
        if type(value) is not bool:
            raise TypeError("Expected bool chunked_skip_empty")
        self._chunked_skip_empty = value

    @property
    def fast_dispatch(self):
        return self._fast_dispatch

    @fast_dispatch.setter
    def fast_dispatch(self, value):
        if type(value) is not bool:
            raise TypeError("Expected bool fast_dispatch")
        self._fast_dispatch = value

    @property
    def expert_policy(self):
        return self._expert_policy

    @property
    def gpu_layers(self):
        return self._gpu_layers

    @property
    def gpu_expert_bytes(self):
        return self._gpu_expert_bytes

    @property
    def expert_slots(self):
        return self._expert_slots.copy()

    @classmethod
    def from_resident(cls, store, resident, cpu_backend, spec, *, max_seq_len=1024,
                      kv_dtype=torch.float16, expert_policy="static-b", cache_mib=0,
                      gpu_expert_backend=None, fast_qsa=True,
                      compact_index_raw: bool = True, sparse_decode: bool = True,
                      chunked_attn: bool = True, fast_dispatch: bool = True,
                      pooled_view: bool = True, fixed_sparse_decode: bool = True,
                      chunked_skip_empty: bool = True, qsa_cuda_graph: bool = True,
                      qsa_cuda_graph_full: bool = False, fused_finite_argmax: bool = False,
                      q9_ops=None):
        if type(fused_finite_argmax) is not bool:
            raise ValueError("Expected boolean fused_finite_argmax")
        if type(fast_dispatch) is not bool:
            raise TypeError("Expected bool fast_dispatch")
        if not isinstance(resident, Q6Resident) or resident.bank.store is not store:
            raise ValueError("Expected a Q6Resident for this store")
        if spec != _TOPOLOGY or spec.ple_indices != (1,):
            raise ValueError("Expected 30 GDN and 10 QSA layers with PLE at blk.1 and Top-8 of 256")
        if not isinstance(cpu_backend, Q6Backend) or cpu_backend.gpu:
            raise ValueError("Expected a CPU Q6Backend")
        if type(fast_qsa) is not bool:
            raise ValueError("Expected a boolean fast_qsa")
        if any(type(flag) is not bool for flag in (sparse_decode, compact_index_raw, chunked_attn,
                                                   pooled_view, fixed_sparse_decode, chunked_skip_empty,
                                                   qsa_cuda_graph, qsa_cuda_graph_full)):
            raise ValueError("Expected boolean QSA options")
        if (expert_policy in ("static-gpu-layers", "dynamic-cache")
                and (not isinstance(gpu_expert_backend, Q6Backend) or not gpu_expert_backend.gpu
                     or gpu_expert_backend is resident.backend
                     or gpu_expert_backend.device != resident.backend.device)):
            raise ValueError("GPU experts require a separate CUDA Q6Backend on the resident device")
        budgets = _expert_budgets(store, expert_policy, cache_mib)
        resident.live()
        ple = Qwen4PLE.from_resident(store, resident, layer=1)
        # WeightStore limits lookup to 128 positions, including all PLE heads.
        lookup = ple.lookup_fn
        row_limit = 128 * ple.cfg.n_heads

        def lookup_ple(rows):
            if len(rows) <= row_limit:
                return lookup(rows)
            return torch.cat([lookup(rows[:row_limit]), lookup(rows[row_limit:])])

        ple.lookup_fn = lookup_ple
        cfg = QSAConfig(max_seq_len=max_seq_len, kv_dtype=kv_dtype,
                        compact_index_raw=compact_index_raw)
        device = torch.device(resident.bank.backend.device)
        rope_cache = Qwen4QSA.build_rope_cache(cfg, device)
        pool = stream = None
        if device.type == "cuda":
            with torch.cuda.device(device):
                pool = torch.cuda.graph_pool_handle()
                stream = torch.cuda.Stream(device=device)
        qsa = {i: Qwen4QSA.from_resident(resident, layer=i, max_seq_len=max_seq_len,
                                        kv_dtype=kv_dtype, compact_index_raw=compact_index_raw,
                                        rope_cache=rope_cache, cuda_graph_pool=pool,
                                        cuda_graph_stream=stream) for i in _QSA}
        model = cls(store, resident.bank, ple, qsa, expert_policy, fast_qsa, fast_dispatch)
        model._cuda_graph_pool, model._cuda_graph_stream = pool, stream
        model.qsa_cuda_graph = qsa_cuda_graph
        model.qsa_cuda_graph_full = qsa_cuda_graph_full
        model.fused_finite_argmax = fused_finite_argmax
        model._q9_ops = q9_ops
        model.sparse_decode = sparse_decode
        model.chunked_attn = chunked_attn
        model.pooled_view = pooled_view
        model.fixed_sparse_decode = fixed_sparse_decode
        model.chunked_skip_empty = chunked_skip_empty
        with ExitStack() as handles:
            for i in range(40):
                backend = gpu_expert_backend if i in budgets else cpu_backend
                layer = handles.enter_context(Q6ExpertLayer(store, backend, i, budget=budgets.get(i, 0)))
                model.experts[i] = layer
                model._expert_slots[i] = layer.slots
                if i in budgets:
                    if layer.retain != 1:
                        raise ValueError(f"GPU expert cache must retain entries at blk.{i}")
                    if expert_policy == "static-gpu-layers":
                        resident.bank.preload_experts(layer)
                    model._gpu_expert_bytes += layer.allocated
            model._gpu_layers = tuple(budgets)
            model._handles = handles.pop_all()
        return model

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._store = self.bank = self.ple = None
        for layer in self.qsa.values():
            clear = getattr(layer, "clear_cuda_graphs", None)
            if clear is not None:
                clear()
        self.qsa.clear()
        self._cuda_graph_pool = self._cuda_graph_stream = None
        self.experts.clear()
        self._handles.close()
        if self._q9_ops is not None:
            ops, self._q9_ops = self._q9_ops, None
            ops.close()

    def _check_open(self):
        if self.bank is None:
            raise RuntimeError("Qwen4 model is closed")
        self.bank.live()

    def new_session(self, state=None):
        return PrefixReuseSession(self, state)

    def new_state(self, device=None):
        self._check_open()
        target = self.bank.backend.device
        if device is not None:
            requested = torch.device(device)
            if requested.type == "cuda" and requested.index is None:
                requested = torch.device("cuda", torch.cuda.current_device())
            if requested != target:
                raise ValueError("State device must match the model weights")
        with torch.inference_mode(False), torch.no_grad():
            return Qwen4FullState(
                {i: GDNState.zeros(8192, 4, 32, 128, 128, target) for i in _GDN},
                {1: PLEState.zeros(self.ple.cfg, target)},
                {i: QSAState.zeros(self.qsa[i].cfg, target) for i in _QSA},
            )

    def _validate_state(self, state, count):
        self._check_open()
        if isinstance(state, Qwen4FullState):
            state._check_idle()
        if (not isinstance(state, Qwen4FullState) or type(state.seq_len) is not int
                or state.seq_len < 0 or state.ple.keys() != {1}
                or state.qsa.keys() != set(_QSA) or state.gdn.keys() != set(_GDN)):
            raise ValueError("Invalid Qwen4 state")
        for i, qsa in state.qsa.items():
            if (qsa.cfg != self.qsa[i].cfg or qsa.seq_len != state.seq_len
                    or state.seq_len + count > qsa.cfg.max_seq_len):
                raise ValueError("Inconsistent or excessive sequence length")

    @contextmanager
    def _transaction(self, state):
        with state._acquire():
            start = state.seq_len
            with torch.inference_mode(False), torch.no_grad():
                work = Qwen4FullState({i: s.clone() for i, s in state.gdn.items()},
                                      {i: s.clone() for i, s in state.ple.items()}, state.qsa, start)
                snaps = {i: s.snapshot_commit() for i, s in state.qsa.items()}
                # Compact scratch rows outside the partial group can also contain old data.
                spare = {i: s.indexer_k_raw[start % s.cfg.compress_ratio:].clone()
                         for i, s in state.qsa.items() if s.cfg.compact_index_raw}
            work._dirty_end = start
            try:
                yield work
            except BaseException:
                with torch.inference_mode():
                    touched = max((s.seq_len for s in state.qsa.values()), default=start)
                    for i, s in state.qsa.items():
                        end = min(max(touched, work._dirty_end), s.cfg.max_seq_len)
                        ratio = s.cfg.compress_ratio
                        s.restore_commit(snaps[i])
                        s.k_cache[start:end].zero_()
                        s.v_cache[start:end].zero_()
                        s.indexer_k_pooled[start // ratio:end // ratio].zero_()
                        if s.cfg.compact_index_raw:
                            s.indexer_k_raw[start % ratio:].copy_(spare[i])
                        else:
                            s.indexer_k_raw[start:end].zero_()
                raise
            state.gdn, state.ple, state.seq_len = work.gdn, work.ple, work.seq_len
            state._bump()

    def _counters(self):
        return self._store.ple_reads, self._store.read_bytes

    def _embed(self, chunk):
        if self.fast_dispatch and len(chunk) == 1:
            tid = int(chunk[0])
            # lookup returns immutable bytes. Give frombuffer writable storage.
            raw = bytearray(self._store.lookup("token_embd.weight", [tid]))
        else:
            ids = chunk.tolist()
            raw = bytearray()
            for offset in range(0, len(ids), 128):
                raw.extend(self._store.lookup("token_embd.weight", ids[offset:offset + 128]))
        rows = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(len(chunk), -1)
        embed = rows.to(device=self.ple.device, dtype=torch.float32)
        return hc_init(embed, self.ple.cfg.hc_count)

    def _qsa_options(self, forward):
        options = dict(fast_path=self.fast_qsa, sparse_decode=self.sparse_decode,
                       chunked_attn=self.chunked_attn, pooled_view=self.pooled_view,
                       fixed_sparse_decode=self.fixed_sparse_decode,
                       chunked_skip_empty=self.chunked_skip_empty, qsa_cuda_graph=self.qsa_cuda_graph,
                       qsa_cuda_graph_full=self.qsa_cuda_graph_full)
        # Inspect only overrides. Never retry a TypeError after a stateful forward.
        if getattr(forward, "__func__", None) is _NATIVE_QSA_FORWARD:
            return options
        try:
            params = signature(forward).parameters
        except (TypeError, ValueError):
            return {key: options[key] for key in ("fast_path", "sparse_decode", "chunked_attn")}
        if any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
            return options
        return {key: value for key, value in options.items() if key in params
                and params[key].kind in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD)}

    def _fast_layers(self, chunk, work, cancel, buffers):
        bank = self.bank
        hidden = self._embed(chunk)
        out = other = mixed = inject = logits = None
        if buffers is not None and hidden.shape == (1, 4, 2048):
            out, other, mixed, inject, logits = buffers
            if hidden is out:
                out, other = other, out
        for i, experts in self.experts.items():
            if cancel is not None:
                _check_cancel(cancel)
            if i == 1:
                hidden = self.ple.forward(chunk, hidden, work.ple[i], check_finite=False)
            if i in work.gdn:
                gdn = work.gdn[i]
                hidden, _ = bank.gdn_moe_layer(i, experts, hidden, gdn.conv_state,
                                               gdn.recurrent_state, out=out, return_stats=False)
            else:
                x, injection = bank.hc_mix(i, hidden, "attn", mixed=mixed, inject=inject)
                forward = self.qsa[i].forward
                y = forward(x, work.qsa[i], **self._qsa_options(forward))
                hidden, _ = bank.qsa_post_moe_layer(i, experts, hidden, y, injection,
                                                    out=out, return_stats=False)
            out, other = other, out
            if cancel is not None:
                _check_cancel(cancel)
        return hidden, logits

    def _run(self, ids, work, *, prefill_chunk, compute_logits=True, all_logits=False,
             cancel=None, record_nodes=False, profile=False, fused_argmax=None):
        _check_chunk(prefill_chunk)
        bank = self.bank
        fast = self.fast_dispatch and not profile and not record_nodes and _can_dispatch(bank)
        logits_buf = None
        nodes = {} if record_nodes else None
        if profile:
            reads, size = self._counters()
            trace = _Profile(torch.cuda.current_stream(bank.backend.device))
            measure = trace.measure
        elif not fast:
            def measure(key, fn, *args, **kwargs):
                return fn(*args, **kwargs)

        for offset in range(0, len(ids), prefill_chunk):
            if cancel is not None:
                _check_cancel(cancel)
            chunk = ids[offset:offset + prefill_chunk]
            # A QSA kernel can write KV before advancing its commit cursor.
            work._dirty_end = work.seq_len + len(chunk)
            if fast:
                buffers = getattr(work, "_decode_buffers", None) if len(chunk) == 1 else None
                hidden, logits_buf = self._fast_layers(chunk, work, cancel, buffers)
            else:
                hidden = measure("embed_ms", self._embed, chunk)
                for i, experts in self.experts.items():
                    _check_cancel(cancel)
                    if i == 1:
                        hidden = measure("ple_ms", self.ple.forward, chunk, hidden, work.ple[i],
                                         check_finite=False)
                    if i in work.gdn:
                        # The caller owns this private state until publication.
                        gdn = work.gdn[i]
                        hidden, stats = measure("gdn_moe_ms", bank.gdn_moe_layer, i, experts, hidden,
                                                gdn.conv_state, gdn.recurrent_state, cancel=None)
                    else:
                        x, inject = measure("qsa_hc_ms", bank.hc_mix, i, hidden, "attn")
                        forward = self.qsa[i].forward
                        y = measure("qsa_attn_ms", forward, x, work.qsa[i], **self._qsa_options(forward))
                        hidden, stats = measure("qsa_post_moe_ms", bank.qsa_post_moe_layer, i,
                                                experts, hidden, y, inject, cancel=None)
                    _check_cancel(cancel)
                    if profile:
                        trace.stats.append(stats)
                    if record_nodes:
                        nodes.setdefault(f"l_last-{i}", []).append(hidden)
            work.seq_len += len(chunk)
            if any(s.seq_len != work.seq_len for s in work.qsa.values()):
                raise ValueError("Inconsistent QSA sequence length")

        result = hidden
        if compute_logits:
            selected = hidden if all_logits else hidden[-1:]
            if fast:
                result = bank.head_logits(selected, out=logits_buf)
            else:
                result = measure("head_ms", bank.head_logits, selected)
            if result.ndim != 2 or len(result) != len(selected) or not result.size(1):
                raise ValueError("Invalid logits")
        # This reduction also completes the stream before querying any event pairs.
        if (fused_argmax is not None and compute_logits and not all_logits and not profile
                and not record_nodes and result.is_cuda and result.dtype == torch.float32
                and result.is_contiguous()):
            result = fused_argmax(result[0])
        elif not torch.isfinite(result).all():
            raise ValueError("Non-finite Qwen4 output")
        if fast:
            if cancel is not None:
                _check_cancel(cancel)
            return result
        outputs = [result]
        if record_nodes:
            recorded = {name: parts[0] if len(parts) == 1 else torch.cat(parts)
                        for name, parts in nodes.items()}
            if compute_logits:
                recorded["logits"] = result
            outputs.append(recorded)
        if profile:
            end_reads, end_size = self._counters()
            outputs.append(trace.finish(end_reads - reads, end_size - size))
        if cancel is not None:
            _check_cancel(cancel)
        return tuple(outputs) if len(outputs) > 1 else result

    @torch.no_grad()
    def forward_chunk(self, token_ids, state, *, compute_logits=True, all_logits=False,
                      cancel=None, record_nodes=False, profile=False, gdn_mode="auto", chunk_size=64):
        if gdn_mode != "auto" or chunk_size != 64:
            raise ValueError("Q6 uses fused GDN with automatic scheduling")
        ids = _token_ids(token_ids)
        _check_chunk(len(ids))
        self._validate_state(state, len(ids))
        _check_cancel(cancel)
        with self._transaction(state) as work:
            result = self._run(ids, work, prefill_chunk=len(ids), compute_logits=compute_logits,
                               all_logits=all_logits, cancel=cancel, record_nodes=record_nodes,
                               profile=profile)
        return result

    @torch.no_grad()
    def prefill(self, token_ids, state, *, prefill_chunk=128, cancel=None,
                record_nodes=False, profile=False):
        _check_chunk(prefill_chunk)
        ids = _token_ids(token_ids)
        self._validate_state(state, len(ids))
        _check_cancel(cancel)
        with self._transaction(state) as work:
            result = self._run(ids, work, prefill_chunk=prefill_chunk, cancel=cancel,
                               record_nodes=record_nodes, profile=profile)
        return result

    @torch.no_grad()
    def generate(self, prompt_ids, state, *, max_new_tokens=64, max_context=None,
                 prefill_chunk=128, stop_token_ids=(248046, 248044), ignore_eos=False,
                 cancel=None, on_token=None, profile=False, forced_tokens=None):
        """Generate from the current prefix. The final emitted token is pending as the next input."""
        _check_chunk(prefill_chunk)
        ids = _token_ids(prompt_ids)
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected nonnegative max_new_tokens")
        self._validate_state(state, len(ids))
        slot = min(s.cfg.max_seq_len for s in state.qsa.values())
        if max_context is None:
            max_context = slot
        if type(max_context) is not int or len(ids) >= max_context:
            raise ValueError("Prompt must be shorter than max_context")
        capacity = min(max_context, slot)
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

        if cancel is not None:
            _check_cancel(cancel)
        reads, size = self._counters()
        started = perf_counter()
        with self._transaction(state) as work:
            next_id = None
            selector = None
            if forced is None and not profile and self.fused_finite_argmax:
                selector = self._token_selector()
            if self.fast_dispatch and not profile and limit > 1:
                next_id = torch.empty(1, dtype=torch.int64, device="cpu")
                if _can_dispatch(self.bank):
                    # Only the transaction owns these buffers. No returned tensor escapes generate.
                    vocab = self.bank.ts["output.weight"].dims[1]
                    work._decode_buffers = tuple(
                        torch.empty(shape, dtype=torch.float32, device=self.bank.backend.device)
                        for shape in ((1, 4, 2048), (1, 4, 2048), (1, 2048), (1, 4), (1, vocab)))
            step_start = started
            for step in range(limit):
                output = self._run(ids, work, prefill_chunk=prefill_chunk, cancel=cancel,
                                   profile=profile, fused_argmax=selector)
                if profile:
                    logits, timings = output
                    result["profile"].append(timings)
                else:
                    logits = output
                scores = None if isinstance(logits, int) else logits[0]
                if step == 0:
                    result["prefill_ms"] = (perf_counter() - started) * 1000
                if forced is None:
                    token = logits if scores is None else scores.argmax().item()
                else:
                    token = forced[step]
                    result["forced_trace"].append(_forced_step(scores, token))
                elapsed = (perf_counter() - step_start) * 1000
                if step == 0:
                    result["first_token_ms"] = elapsed
                else:
                    result["decode_step_ms"].append(elapsed)
                if cancel is not None:
                    _check_cancel(cancel)
                result["tokens"].append(token)
                if on_token is not None:
                    on_token(token)
                if not ignore_eos and token in stops:
                    result["stop_reason"] = "eos"
                    result["early_eos"] = step + 1 < limit
                    break
                if next_id is None:
                    ids = torch.tensor([token], dtype=torch.int64)
                else:
                    next_id[0] = token
                    ids = next_id
                step_start = perf_counter()

            steps = result["decode_step_ms"]
            if steps:
                result["decode_tok_s"] = 1000 * len(steps) / sum(steps)
            end_reads, end_size = self._counters()
            result.update(ple_reads=end_reads - reads, read_bytes=end_size - size)
            if cancel is not None:
                _check_cancel(cancel)
        return result
