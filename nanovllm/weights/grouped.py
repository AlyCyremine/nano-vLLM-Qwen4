"""Single-device Q3 bindings. All plans on one backend share a serialized arena."""
import ctypes as C
from concurrent.futures import CancelledError
from contextlib import contextmanager

import numpy as np
import torch

from .bridge import Backend
from .manifest import LOCK, REV, placement
from nanovllm.engine.memory_plan import MIB, MemoryPlan

P, I, S = C.c_void_p, C.c_int, C.c_size_t


class Spec(C.Structure):
    _fields_ = [("type", I), ("k", I), ("rows", I), ("stride", S), ("address", P)]


class Stats(C.Structure):
    _fields_ = ([(k, C.c_double) for k in ("upload_ms", "compute_ms", "io_ms", "total_ms")] +
                [(k, C.c_uint64) for k in ("bytes", "hits", "misses", "calls", "evictions")])

    def as_dict(self):
        return {k: getattr(self, k) for k, _ in self._fields_}


def bindings(lib):
    ptr, sizes = C.POINTER(P), C.POINTER(S)
    lib.q3_arena.argtypes = [P, I, ptr]
    lib.q3_bank.argtypes = [P, C.POINTER(Spec), I, ptr, sizes]
    lib.q3_linear.argtypes = [P, I, I, I, I, I, I, P, P, P]
    lib.q3_experts.argtypes = [P, C.POINTER(Spec), S, ptr, sizes]
    lib.q3_forward.argtypes = [P, P, P, P, I, P, C.POINTER(Stats)]
    lib.q3_info.argtypes, lib.q3_info.restype = [P, sizes], None
    for f in (lib.q3_experts_free, lib.q3_reset, lib.q3_bank_free, lib.q3_drop):
        f.argtypes, f.restype = [P], None


def view(store, t):
    return np.frombuffer(store.maps[t.part], np.uint8, count=t.size, offset=LOCK[t.part][1]+t.offset)


def spec(t, array):
    return Spec(t.type, *t.dims[:2], t.expert_stride or t.size, array.ctypes.data)


class GroupedBackend(Backend):
    binary = "q3_bridge.dll"

    def __init__(self, folder, device, threads=8, *, binary=None):
        if binary is not None:
            if (not isinstance(binary, str) or not binary or binary != binary.strip()
                    or binary in (".", "..") or any(c in binary for c in "/\\:\0")):
                raise ValueError("Expected a single DLL filename")
            self.binary = binary
        super().__init__(folder, device, threads)
        self.arena = P()
        self.children = set()
        try:
            bindings(self.lib)
            self.check(self.lib.q3_arena(self.ptr, threads, C.byref(self.arena)))
        except BaseException:
            super().close()
            raise

    def info(self):
        with self.lock:
            self.live()
            sizes = (S*3)()
            self.lib.q3_info(self.arena, sizes)
            return dict(reserved=sizes[0], peak=sizes[1], graphs=sizes[2])

    def close(self):
        with self.lock:
            for obj in tuple(self.children):
                obj.close()
            if self.arena:
                self.lib.q3_drop(self.arena)
                self.arena = None
            super().close()


class Handle:
    @contextmanager
    def _construct(self, free_name, *, lease=None):
        backend = self.backend
        with backend.lock:
            backend.live()
            try:
                yield
                backend.children.add(self)
                if lease is not None:
                    lease.leases += 1
            except BaseException as error:
                try:
                    if self.ptr:
                        getattr(backend.lib, free_name)(self.ptr)
                        self.ptr = None
                    backend.children.discard(self)
                except BaseException as cleanup_error:
                    raise error from cleanup_error
                raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def live(self):
        self.backend.live()
        if not self.ptr:
            raise RuntimeError("Closed Q3 handle")


class PackedBank(Handle):
    """All GPU quantized matrices share one GGML buffer, including the Q6_K head."""
    def __init__(self, store, gpu):
        self.backend, self.ptr = gpu, P()
        self.allocated = S()
        self.ts = {t.name: t for t in store.tensors.values() if placement(t.name) == "cuda"
                   and t.type not in (0, 30)}
        self.idx = {name: i for i, name in enumerate(self.ts)}
        arrays = []
        specs = (Spec * len(self.ts))()
        try:
            for i, t in enumerate(self.ts.values()):
                arrays.append(view(store, t))
                specs[i] = spec(t, arrays[-1])
            with self._construct("q3_bank_free"):
                gpu.check(gpu.lib.q3_bank(gpu.arena, specs, len(specs), C.byref(self.ptr),
                                          C.byref(self.allocated)))
        finally:
            arrays.clear()

    def linear(self, name, x, up=None, down=None, *, out=None):
        b = self.backend
        with b.lock:
            self.live()
            if (up is None) != (down is None):
                raise ValueError("Incomplete SwiGLU")
            n = self.ts[down or name].dims[1]
            k = self.ts[name].dims[0]
            if (x.device != b.device or x.dtype != torch.float32 or not x.is_contiguous()
                    or x.requires_grad or x.ndim != 2 or x.size(1) != k or not 1 <= len(x) <= 128):
                raise ValueError("Expected contiguous CUDA FP32 inputs")
            if out is None:
                out = x.new_empty((len(x), n))
            if (out.shape != (len(x), n) or out.device != b.device or out.dtype != x.dtype
                    or not out.is_contiguous() or out.requires_grad):
                raise ValueError("Invalid output storage")
            stream = torch.cuda.current_stream()
            out.record_stream(stream)
            b.check(b.lib.q3_linear(self.ptr, self.idx[name], self.idx[up] if up else -1,
                                    self.idx[down] if down else -1, len(x), k, n,
                                    x.data_ptr(), out.data_ptr(), stream.cuda_stream))
            return out

    def close(self):
        with self.backend.lock:
            if self.ptr:
                self.backend.lib.q3_bank_free(self.ptr)
                self.ptr = None
                self.backend.children.remove(self)


class ResidentV3(Handle):
    def __init__(self, store, gpu, mem, length=1024, *, grouped=True):
        from nanovllm.layers.rotary_embedding import RotaryEmbedding
        self.plan = MemoryPlan.for_store(store, length, gpu)
        self.plan.require(mem["free"], mem["host"], mem["commit"])
        self.bank = PackedBank(store, gpu) if grouped else None
        self.separate = {}
        self.dense, self.pools = {}, {}
        self.rope = None
        try:
            for t in store.tensors.values():
                if not grouped and placement(t.name) == "cuda" and t.type not in (0, 30):
                    self.separate[t.name] = gpu.upload(t.type, t.dims[0], store.rows(t.name, 0, t.dims[1]))
                if placement(t.name) == "cuda" and t.type in (0, 30):
                    data = bytearray(store.rows(t.name, 0, t.dims[1] if len(t.dims) == 2 else 1))
                    dtype = torch.bfloat16 if t.type == 30 else torch.float32
                    tensor = torch.frombuffer(data, dtype=dtype).reshape(t.dims[::-1])
                    self.dense[t.name] = tensor.to(gpu.device)
            self.pools = {k: torch.zeros(v, dtype=torch.uint8, device=gpu.device)
                          for k, v in self.plan.pools().items()}
            self.rope = RotaryEmbedding(256, 64, length, 10000000).to(gpu.device)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.bank:
            self.bank.close()
        for m in self.separate.values():
            m.close()
        self.separate.clear()
        self.dense.clear()
        self.pools.clear()
        self.rope = None


class ExpertLayer(Handle):
    """One cache namespace per revision, layer and quantization tuple. CPU reads mapped leaves."""
    def __init__(self, store, backend, layer, budget=0):
        if type(layer) is not int or not 0 <= layer < 40 or not 0 <= budget <= 64*MIB:
            raise ValueError("Invalid layer or budget")
        self.store, self.backend, self.ptr = store, backend, P()
        ts = [store.tensors[f"blk.{layer}.ffn_{p}_exps.weight"] for p in ("gate", "up", "down")]
        self.namespace = (REV, layer, tuple(t.dtype for t in ts))
        self.stride = sum(t.expert_stride for t in ts)
        self._init_experts(ts, int(budget), view)

    def _init_experts(self, ts, budget, get_view):
        backend = self.backend
        self.arrays = []
        specs = (Spec * 3)()
        sizes = (S * 3)()
        try:
            for i, t in enumerate(ts):
                self.arrays.append(get_view(self.store, t))
                specs[i] = spec(t, self.arrays[-1])
            with self._construct("q3_experts_free", lease=self.store):
                backend.check(backend.lib.q3_experts(backend.arena, specs, budget, C.byref(self.ptr), sizes))
                self.slots, self.allocated, self.retain = sizes
        except BaseException:
            self.arrays.clear()
            raise

    def reset(self):
        with self.backend.lock:
            self.live()
            self.backend.lib.q3_reset(self.ptr)

    def __call__(self, x, ids, probs, cancel=None):
        b = self.backend
        if (x.ndim != 2 or not 1 <= len(x) <= 128 or x.size(1) != 2048
                or ids.shape != (len(x), 8) or probs.shape != ids.shape):
            raise ValueError("Invalid layer shapes")
        for t, dtype in ((x, torch.float32), (ids, torch.int32), (probs, torch.float32)):
            if t.device.type != "cpu" or not t.is_contiguous() or t.dtype != dtype or t.requires_grad:
                raise ValueError("Expected contiguous CPU FP32 and int32")
        with b.lock:
            self.live()
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            out = torch.empty_like(x)
            stats = Stats()
            b.check(b.lib.q3_forward(self.ptr, x.data_ptr(), ids.data_ptr(), probs.data_ptr(),
                                     len(x), out.data_ptr(), C.byref(stats)))
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            return out, stats.as_dict()

    def close(self):
        with self.backend.lock:
            if self.ptr:
                self.backend.lib.q3_experts_free(self.ptr)
                self.ptr = None
                self.arrays.clear()
                self.store.leases -= 1
                self.backend.children.remove(self)
