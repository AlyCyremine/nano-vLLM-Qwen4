"""Q6 fused single-sequence inference. GGML owns the packed weights and scratch."""
import ctypes as C
from collections.abc import Mapping
from concurrent.futures import CancelledError
from contextlib import ExitStack
from math import prod

import numpy as np
import torch

from .bridge import Backend
from .grouped import (I, P, S, ExpertLayer, GroupedBackend, Handle, Stats, bindings, view)
from .manifest import REV, placement
from nanovllm.engine.memory_plan import MIB, MemoryPlan


class Q6Spec(C.Structure):
    _fields_ = [("type", I), ("ndims", I), ("ne", C.c_int64 * 4),
                ("bytes", S), ("src", P)]


_HC = ("hc_attn_norm", "hc_attn_down_inject", "hc_attn_up")
_GDN = ("attn_qkv_gate", "ssm_conv1d", "ssm_dt", "ssm_a", "ssm_beta_alpha",
        "ssm_norm", "ssm_out")
_POST = ("hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up", "ffn_gate_inp",
         "ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")
_HEAD = ("output_hc_norm", "output_hc_down", "output_hc_up", "output")


class Q6LayerIds(C.Structure):
    _fields_ = [(name, I) for name in _HC + _GDN + _POST]


class Q6QsaPostIds(C.Structure):
    _fields_ = [(name, I) for name in _POST]


class Q6HandoffStats(C.Structure):
    _fields_ = [
        ("gdn_input_handoff_ms", C.c_double),
        ("gdn_g1_ms", C.c_double),
        ("gdn_d2h_ms", C.c_double),
        ("gdn_g2_launch_ms", C.c_double),
        ("gdn_route_ms", C.c_double),
        ("gdn_cpu_expert_ms", C.c_double),
        ("gdn_g2_join_wait_ms", C.c_double),
        ("gdn_h2d_ms", C.c_double),
        ("gdn_g3_ms", C.c_double),
        ("gdn_output_enqueue_ms", C.c_double),
        ("gdn_calls", C.c_uint64),
        ("qsa_input_handoff_ms", C.c_double),
        ("qsa_g1_ms", C.c_double),
        ("qsa_d2h_ms", C.c_double),
        ("qsa_g2_launch_ms", C.c_double),
        ("qsa_route_ms", C.c_double),
        ("qsa_cpu_expert_ms", C.c_double),
        ("qsa_g2_join_wait_ms", C.c_double),
        ("qsa_h2d_ms", C.c_double),
        ("qsa_g3_ms", C.c_double),
        ("qsa_output_enqueue_ms", C.c_double),
        ("qsa_calls", C.c_uint64),
        ("hc_transfer_ms", C.c_double),
        ("hc_compute_ms", C.c_double),
        ("hc_enqueue_ms", C.c_double),
        ("hc_calls", C.c_uint64),
        ("linear_transfer_ms", C.c_double),
        ("linear_compute_ms", C.c_double),
        ("linear_enqueue_ms", C.c_double),
        ("linear_calls", C.c_uint64),
        ("head_transfer_ms", C.c_double),
        ("head_compute_ms", C.c_double),
        ("head_enqueue_ms", C.c_double),
        ("head_calls", C.c_uint64),
    ]

    def as_dict(self):
        return {name: getattr(self, name) for name, _ in self._fields_}


def _handoff_api(lib):
    return (getattr(lib, "q6_handoff_enable", None),
            getattr(lib, "q6_handoff_reset", None),
            getattr(lib, "q6_handoff_read", None))


def _bindings(lib):
    bindings(lib)
    ptr = C.POINTER(P)
    stats = C.POINTER(Stats)
    lib.q6_arena.argtypes = [P, I, S, ptr]
    lib.q6_bank.argtypes = [P, C.POINTER(Q6Spec), I, ptr, C.POINTER(S)]
    lib.q6_bank_free.argtypes, lib.q6_bank_free.restype = [P], None
    lib.q6_linear.argtypes = [P, I, I, I, I, I, I, P, P, P]
    lib.q6_hc_mix.argtypes = [P, I, I, I, I, P, P, P, P]
    lib.q6_head_logits.argtypes = [P, I, I, I, I, I, P, P, P]
    lib.q6_gdn_moe_layer.argtypes = [P, P, I, I, C.POINTER(Q6LayerIds), P, P, P, P, P, stats]
    lib.q6_qsa_post_moe_layer.argtypes = [P, P, I, I, C.POINTER(Q6QsaPostIds), P, P, P, P, P, stats]
    lib.q6_experts_preload.argtypes = [P, stats]
    enable, reset, read = _handoff_api(lib)
    if all(fn is not None for fn in (enable, reset, read)):
        enable.argtypes = [P, I]
        reset.argtypes = [P]
        read.argtypes = [P, C.POINTER(Q6HandoffStats)]
        enable.restype = reset.restype = read.restype = I


class Q6Backend(GroupedBackend):
    binary = "q6_bridge.dll"

    def __init__(self, folder, device, threads=8, *, binary="q6_bridge.dll", scratch_bytes=0):
        if type(threads) is not int or not 1 <= threads <= 64:
            raise ValueError("Expected 1..64 threads")
        if type(scratch_bytes) is not int or not 0 <= scratch_bytes < 2**(8*C.sizeof(S)):
            raise ValueError("Invalid scratch size")
        if (not isinstance(binary, str) or not binary or binary != binary.strip()
                or binary in (".", "..") or any(c in binary for c in "/\\:\0")):
            raise ValueError("Expected a single DLL filename")
        self.binary = binary
        # Open the session directly so a custom arena never coexists with a Q3 arena.
        Backend.__init__(self, folder, device, threads)
        self.arena = P()
        self.children = set()
        try:
            _bindings(self.lib)
            self.check(self.lib.q6_arena(self.ptr, threads, scratch_bytes, C.byref(self.arena)))
        except BaseException:
            Backend.close(self)
            raise


class Q6ExpertLayer(ExpertLayer):
    """A GPU layer may reserve all 256 experts, beyond Q3's 64 MiB cache limit."""
    def __init__(self, store, backend, layer, budget=None):
        if not isinstance(backend, Q6Backend) or type(layer) is not int or not 0 <= layer < 40:
            raise ValueError("Expected a Q6 backend and layer 0..39")
        ts = [store.tensors[f"blk.{layer}.ffn_{part}_exps.weight"] for part in ("gate", "up", "down")]
        self.stride = sum(t.expert_stride for t in ts)
        capacity = 256 * self.stride if backend.gpu else 0
        if budget is None:
            budget = capacity
        if type(budget) is not int or not 0 <= budget <= capacity:
            raise ValueError("Invalid expert budget")
        self.store, self.backend, self.ptr = store, backend, P()
        self.namespace = (REV, layer, tuple(t.dtype for t in ts))
        self._init_experts(ts, budget, view)


def _cancel(cancel):
    if cancel is not None:
        if not callable(getattr(cancel, "is_set", None)):
            raise TypeError("Expected a cancellation event")
        if cancel.is_set():
            raise CancelledError()


def _name(prefix, key):
    suffix = {"ssm_dt": ".bias", "ssm_a": ""}.get(key, ".weight")
    return prefix + key + suffix


def _overlap(a, b):
    return a.data_ptr() < b.data_ptr() + b.nbytes and b.data_ptr() < a.data_ptr() + a.nbytes


def _bank_names():
    names = {_name("", key) for key in _HEAD}
    for layer in range(40):
        prefix = f"blk.{layer}."
        keys = _HC + _POST if layer % 4 == 3 else _HC + _GDN + _POST
        names.update(_name(prefix, key) for key in keys)
    return names


_BANK_NAMES = _bank_names()


def _in_bank(t):
    return t.type not in (0, 30) or t.name in _BANK_NAMES


class Q6PackedBank(Handle):
    max_batch = 256

    def __init__(self, store, gpu):
        if not isinstance(gpu, Q6Backend) or not gpu.gpu:
            raise ValueError("Expected a CUDA Q6Backend")
        self.backend, self.store, self.ptr = gpu, store, P()
        self.allocated = S()
        self.gdn_ids, self.qsa_post_ids, self.hc_ids = {}, {}, {}
        self.ts = {t.name: t for t in store.tensors.values()
                   if placement(t.name) == "cuda" and _in_bank(t)}
        self.idx = {name: i for i, name in enumerate(self.ts)}
        self.head_ids = tuple(self.idx[_name("", key)] for key in _HEAD)
        for layer in range(40):
            prefix = f"blk.{layer}."
            def indices(keys):
                return tuple(self.idx[_name(prefix, key)] for key in keys)

            self.hc_ids[layer, "attn"] = indices(_HC)
            self.hc_ids[layer, "ffn"] = indices(_POST[:3])
            if layer % 4 == 3:
                self.qsa_post_ids[layer] = Q6QsaPostIds(*indices(_POST))
            else:
                self.gdn_ids[layer] = Q6LayerIds(*indices(_HC + _GDN + _POST))
        self._gdn_id_ptrs = {layer: C.byref(ids) for layer, ids in self.gdn_ids.items()}
        self._qsa_post_id_ptrs = {layer: C.byref(ids) for layer, ids in self.qsa_post_ids.items()}
        arrays = []
        specs = (Q6Spec * len(self.ts))()
        try:
            for i, t in enumerate(self.ts.values()):
                raw = view(store, t)
                dtype = t.type
                if dtype == 30:
                    # Expand BF16 weight bits into F32 storage by zeroing the low 16 bits.
                    raw = raw.view(np.uint16).astype(np.uint32)
                    raw <<= 16
                    dtype = 0
                arrays.append(raw)
                specs[i] = Q6Spec(dtype, len(t.dims), (C.c_int64 * 4)(*t.dims),
                                  raw.nbytes, raw.ctypes.data)
            with self._construct("q6_bank_free"):
                gpu.check(gpu.lib.q6_bank(gpu.arena, specs, len(specs), C.byref(self.ptr),
                                          C.byref(self.allocated)))
        finally:
            raw = None
            arrays.clear()

    def close(self):
        with self.backend.lock:
            if self.ptr:
                self.backend.lib.q6_bank_free(self.ptr)
                self.ptr = None
                self.backend.children.remove(self)

    @property
    def has_handoff_profile(self) -> bool:
        b = self.backend
        with b.lock:
            self.live()
            return all(fn is not None for fn in _handoff_api(b.lib))

    def _handoff_call(self, name, *args):
        b = self.backend
        with b.lock:
            self.live()
            if any(fn is None for fn in _handoff_api(b.lib)):
                raise NotImplementedError("Q6 handoff profiling is unavailable")
            b.check(getattr(b.lib, name)(self.ptr, *args))

    def set_handoff_profile(self, enabled: bool):
        if type(enabled) is not bool:
            raise TypeError("enabled must be a bool")
        self._handoff_call("q6_handoff_enable", int(enabled))
        self._handoff_enabled = enabled

    def reset_handoff_profile(self):
        self._handoff_call("q6_handoff_reset")

    def read_handoff_profile(self) -> dict:
        stats = Q6HandoffStats()
        self._handoff_call("q6_handoff_read", C.byref(stats))
        return stats.as_dict()

    def _tensor(self, x, shape):
        if (not isinstance(x, torch.Tensor) or x.shape != shape or x.device != self.backend.device
                or x.dtype != torch.float32 or not x.is_contiguous() or x.requires_grad
                or x.is_neg() or x.is_conj()):
            raise ValueError(f"Expected contiguous CUDA FP32 {shape} without gradients")

    def _batch(self, x, *dims):
        if not isinstance(x, torch.Tensor) or x.ndim != len(dims) + 1 or not 1 <= len(x) <= 256:
            raise ValueError("Expected 1..256 tokens")
        self._tensor(x, (len(x), *dims))
        return len(x)

    def _stream(self, stream, *tensors):
        current = torch.cuda.current_stream(self.backend.device)
        if stream is not None and (not isinstance(stream, torch.cuda.Stream) or stream != current):
            raise ValueError("Expected the current CUDA stream")
        for tensor in tensors:
            tensor.record_stream(current)
        return current.cuda_stream

    def linear(self, name, x, up=None, down=None, *, out=None, stream=None, cancel=None):
        b = self.backend
        with b.lock:
            self.live()
            _cancel(cancel)
            if (up is None) != (down is None):
                raise ValueError("Incomplete SwiGLU")
            k, n = self.ts[name].dims
            if up is not None:
                if self.ts[up].dims != (k, n) or self.ts[down].dims[0] != n:
                    raise ValueError("Invalid SwiGLU dimensions")
                n = self.ts[down].dims[1]
            batch = self._batch(x, k)
            if out is None:
                out = x.new_empty((batch, n))
            self._tensor(out, (batch, n))
            if _overlap(x, out):
                raise ValueError("Overlapping linear buffers")
            handle = self._stream(stream, x, out)
            b.check(b.lib.q6_linear(self.ptr, self.idx[name], self.idx[up] if up else -1,
                                    self.idx[down] if down else -1, batch, k, n,
                                    x.data_ptr(), out.data_ptr(), handle))
            _cancel(cancel)
            return out

    def hc_mix(self, layer, residual, kind="attn", *, stream=None, cancel=None, mixed=None, inject=None):
        b = self.backend
        with b.lock:
            self.live()
            _cancel(cancel)
            if type(layer) is not int or (layer, kind) not in self.hc_ids:
                raise ValueError("Invalid HC layer or kind")
            batch = self._batch(residual, 4, 2048)
            if mixed is None:
                mixed = residual.new_empty((batch, 2048))
            else:
                self._tensor(mixed, (batch, 2048))
                if _overlap(mixed, residual):
                    raise ValueError("Overlapping HC buffers")
            if inject is None:
                inject = residual.new_empty((batch, 4))
            else:
                self._tensor(inject, (batch, 4))
                if _overlap(inject, residual) or _overlap(inject, mixed):
                    raise ValueError("Overlapping HC buffers")
            handle = self._stream(stream, residual, mixed, inject)
            b.check(b.lib.q6_hc_mix(self.ptr, *self.hc_ids[layer, kind], batch, residual.data_ptr(),
                                    mixed.data_ptr(), inject.data_ptr(), handle))
            _cancel(cancel)
            return mixed, inject

    def head_logits(self, residual, *, stream=None, cancel=None, out=None):
        b = self.backend
        with b.lock:
            self.live()
            _cancel(cancel)
            batch = self._batch(residual, 4, 2048)
            shape = (batch, self.ts["output.weight"].dims[1])
            if out is None:
                out = residual.new_empty(shape)
            else:
                self._tensor(out, shape)
                if _overlap(out, residual):
                    raise ValueError("Overlapping head buffers")
            handle = self._stream(stream, residual, out)
            b.check(b.lib.q6_head_logits(self.ptr, *self.head_ids, batch, residual.data_ptr(),
                                         out.data_ptr(), handle))
            _cancel(cancel)
            return out

    def _experts(self, experts, layer):
        if (not isinstance(experts, ExpertLayer) or experts.store is not self.store
                or type(layer) is not int or experts.namespace[1] != layer
                or not isinstance(experts.backend, Q6Backend)
                or experts.backend is self.backend):
            raise ValueError("Expected matching experts on a separate Q6 backend")
        experts.live()

    def preload_experts(self, experts, *, cancel=None):
        if not isinstance(experts, ExpertLayer):
            raise TypeError("Expected ExpertLayer")
        with self.backend.lock, experts.backend.lock:
            self.live()
            self._experts(experts, experts.namespace[1])
            _cancel(cancel)
            stats = Stats()
            self.backend.check(self.backend.lib.q6_experts_preload(experts.ptr, C.byref(stats)))
            _cancel(cancel)
            return stats.as_dict()

    def gdn_moe_layer(self, layer, experts, hidden, conv_state, rec_state, *,
                      stream=None, cancel=None, out=None, return_stats: bool = True):
        if type(return_stats) is not bool:
            raise TypeError("Expected bool return_stats")
        b = self.backend
        if not isinstance(experts, ExpertLayer):
            raise TypeError("Expected ExpertLayer")
        with b.lock, experts.backend.lock:
            self.live()
            self._experts(experts, layer)
            _cancel(cancel)
            if layer not in self.gdn_ids:
                raise ValueError("Expected a GDN layer")
            batch = self._batch(hidden, 4, 2048)
            self._tensor(conv_state, (8192, 3))
            self._tensor(rec_state, (32, 128, 128))
            if any(_overlap(a, c) for a, c in ((hidden, conv_state), (hidden, rec_state),
                                               (conv_state, rec_state))):
                raise ValueError("Overlapping GDN buffers")
            if out is None:
                out = torch.empty_like(hidden)
            else:
                self._tensor(out, hidden.shape)
                if _overlap(out, hidden) or _overlap(out, conv_state) or _overlap(out, rec_state):
                    raise ValueError("Overlapping GDN output buffers")
            handle = self._stream(stream, hidden, out, conv_state, rec_state)
            # Cancellation during CPU routing must leave the caller's history intact.
            conv, rec = conv_state, rec_state
            if cancel is not None:
                conv, rec = conv_state.clone(), rec_state.clone()
            stats = Stats() if return_stats else None
            stats_ptr = C.byref(stats) if return_stats else None
            ptrs = getattr(self, "_gdn_id_ptrs", None)
            ids_ptr = ptrs.get(layer) if ptrs is not None else None
            if ids_ptr is None:
                ids_ptr = C.byref(self.gdn_ids[layer])
            b.check(b.lib.q6_gdn_moe_layer(self.ptr, experts.ptr, layer, batch,
                                           ids_ptr, hidden.data_ptr(), out.data_ptr(),
                                           conv.data_ptr(), rec.data_ptr(), handle, stats_ptr))
            if cancel is not None:
                _cancel(cancel)
                conv_state.copy_(conv)
                rec_state.copy_(rec)
            return out, stats.as_dict() if return_stats else None

    def qsa_post_moe_layer(self, layer, experts, hidden, y_qsa, inj_attn, *,
                           stream=None, cancel=None, out=None, return_stats: bool = True):
        if type(return_stats) is not bool:
            raise TypeError("Expected bool return_stats")
        b = self.backend
        if not isinstance(experts, ExpertLayer):
            raise TypeError("Expected ExpertLayer")
        with b.lock, experts.backend.lock:
            self.live()
            self._experts(experts, layer)
            _cancel(cancel)
            if layer not in self.qsa_post_ids:
                raise ValueError("Expected a QSA layer")
            batch = self._batch(hidden, 4, 2048)
            self._tensor(y_qsa, (batch, 2048))
            self._tensor(inj_attn, (batch, 4))
            if out is None:
                out = torch.empty_like(hidden)
            else:
                self._tensor(out, hidden.shape)
                if _overlap(out, hidden) or _overlap(out, y_qsa) or _overlap(out, inj_attn):
                    raise ValueError("Overlapping QSA_POST output buffers")
            handle = self._stream(stream, hidden, y_qsa, inj_attn, out)
            stats = Stats() if return_stats else None
            stats_ptr = C.byref(stats) if return_stats else None
            ptrs = getattr(self, "_qsa_post_id_ptrs", None)
            ids_ptr = ptrs.get(layer) if ptrs is not None else None
            if ids_ptr is None:
                ids_ptr = C.byref(self.qsa_post_ids[layer])
            b.check(b.lib.q6_qsa_post_moe_layer(self.ptr, experts.ptr, layer, batch,
                                                ids_ptr, hidden.data_ptr(),
                                                y_qsa.data_ptr(), inj_attn.data_ptr(), out.data_ptr(),
                                                handle, stats_ptr))
            _cancel(cancel)
            return out, stats.as_dict() if return_stats else None


class _Dense(Mapping):
    """Keep QSA/PLE resident. Materialize fused weights only for legacy PyTorch callers."""
    def __init__(self, store, bank):
        self.store, self.bank = store, bank
        self.tensors = {t.name: t for t in store.tensors.values()
                        if placement(t.name) == "cuda" and t.type in (0, 30)}
        self.cached = {}
        try:
            for name in self.tensors:
                if name not in bank.idx:
                    self.cached[name] = self._load(name)
        except BaseException:
            self.clear()
            raise

    def _load(self, name):
        t = self.tensors[name]
        raw = bytearray(self.store.rows(name, 0, t.dims[1] if len(t.dims) == 2 else 1))
        dtype = torch.bfloat16 if t.type == 30 else torch.float32
        tensor = torch.frombuffer(raw, dtype=dtype).reshape(t.dims[::-1])
        # QSA/PLE consume FP32. Preserve the source dtype for legacy bank lookups.
        return tensor.to(device=self.bank.backend.device,
                         dtype=dtype if name in self.bank.idx else torch.float32)

    def __getitem__(self, name):
        self.bank.live()
        if name in self.cached:
            return self.cached[name]
        return self._load(name)

    def __iter__(self):
        return iter(self.tensors)

    def __len__(self):
        return len(self.tensors)

    def clear(self):
        self.cached.clear()
        self.tensors.clear()


def _bank_bytes(t, gpu):
    if t.type == 30:
        # Q6Spec uploads F32 storage directly. There is no second dense copy.
        return prod(t.dims) * 4
    if gpu is not None:
        return gpu.allocation(t)
    # The pinned b13735 CUDA bank pads the 256-wide Q8_0 projections
    # to a 512-element last row, then aligns the allocation to 128 bytes.
    if t.type == 8 and t.dims[0] == 256:
        return (t.size + 8 * 34 + 127) // 128 * 128
    return t.size


def plan_q6_memory(store, gpu, mem, *, length=1024, expert_policy="static-b", cache_mib=0,
                   max_length=1024, prefill_chunk=128, compact_state=False, chunked_attn: bool = True):
    """Budget Q6 state clones and per-layer RoPE unless compact Q7 is requested."""
    if type(prefill_chunk) is not int or not 1 <= prefill_chunk <= 256:
        raise ValueError("Expected prefill_chunk in 1..256")
    if type(chunked_attn) is not bool:
        raise ValueError("Expected boolean chunked_attn")
    if type(compact_state) is not bool:
        raise ValueError("Expected boolean compact_state")
    use_gpu = expert_policy in ("static-gpu-layers", "dynamic-cache")
    if (type(cache_mib) is not int
            or (use_gpu and not 1 <= cache_mib <= 2048)
            or (not use_gpu and (expert_policy != "static-b" or cache_mib != 0))):
        raise ValueError("Invalid Q6 expert policy/cache combination")
    expert_budget = cache_mib * MIB
    expert_scratch = 16 * MIB if use_gpu else 0
    MemoryPlan.validate_length(length, max_length)
    # Q6 CLI and benchmark use a frozen offline admission threshold before
    # opening the backend. The live check and extended contexts use R8.
    legacy = gpu is None and max_length == 1024 and not compact_state and prefill_chunk == 128
    if legacy:
        plan = MemoryPlan.for_store(store, length)
        breakdown = plan.items()
    else:
        bank = dense = 0
        for t in store.tensors.values():
            if placement(t.name) != "cuda":
                continue
            if _in_bank(t):
                bank += _bank_bytes(t, gpu)
            else:
                dense += t.size * (2 if t.type == 30 else 1)
        plan = MemoryPlan(bank + dense, length)
        copies = 1 if compact_state else 2
        pools = plan.pools()
        attn = (2 * length * 512 * 4 + 2 * 16 * prefill_chunk * length * 4
                if length > 2048 and not (compact_state and chunked_attn) else 0)
        breakdown = dict(
            bank_weights=bank, dense_weights=dense,
            gdn=2 * pools["gdn"], gdn_conv=2 * pools["gdn_conv"],
            ple_conv=2 * pools["ple_conv"], kv=copies * 10 * length * 2 * 512 * 2,
            pooled_index=copies * 10 * (length // 4) * 128 * 4,
            raw_index=copies * 10 * (3 if compact_state else length) * 128 * 4,
            rope=(1 if compact_state else 10) * length * 64 * 4,
            workspace=max(192 * MIB, attn),
            backend_allowance=640 * MIB, reserve=plan.reserve)
    breakdown.update(expert_budget=expert_budget, expert_scratch=expert_scratch)
    total_vram_need = sum(breakdown.values())
    for name, key, need in (("RAM", "host", 6 * 1024 * MIB),
                            ("commit", "commit", 5 * 1024 * MIB),
                            ("CUDA", "free", total_vram_need)):
        if mem[key] < need:
            raise MemoryError(f"{name}: need {need}, available {mem[key]}")
    result = dict(plan=plan, expert_budget=expert_budget, expert_scratch=expert_scratch,
                  total_vram_need=total_vram_need, remaining=mem["free"] - total_vram_need)
    # Size-only offline manifests have no dtype information for an R8 report.
    if not legacy or all(hasattr(t, "type") for t in store.tensors.values()):
        result["breakdown"] = breakdown
    return result


class Q6Resident(Handle):
    def __init__(self, store, gpu, mem, length=1024, *, max_length=1024, check_memory=True):
        if type(check_memory) is not bool:
            raise ValueError("Expected boolean check_memory")
        self.backend = gpu
        self.plan = MemoryPlan.for_store(store, length, gpu, max_length=max_length)
        if check_memory:
            self.plan.require(mem["free"], mem["host"], mem["commit"])
        self.separate, self.pools = {}, {}
        # The model owns the actual state tensors via new_state().
        self.pool_budgets = self.plan.pools()
        self.rope = None
        self.ptr = None
        with gpu.lock, ExitStack() as cleanup:
            self.bank = cleanup.enter_context(Q6PackedBank(store, gpu))
            self.dense = _Dense(store, self.bank)
            cleanup.callback(self.dense.clear)
            self.ptr = self.bank.ptr
            gpu.children.add(self)
            cleanup.pop_all()

    def close(self):
        with self.backend.lock:
            if self.ptr:
                self.bank.close()
                self.ptr = None
                self.dense.clear()
                self.pools.clear()
                self.rope = None
                self.backend.children.remove(self)

