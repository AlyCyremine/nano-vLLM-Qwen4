"""Inference-only, synchronous Windows GGML bridge for Q2."""
import ctypes as C
import os
from pathlib import Path
from threading import RLock

import torch

from .gguf import TYPES


def library(folder, binary="q2_bridge.dll"):
    folder = Path(folder).resolve(strict=True)
    with os.add_dll_directory(str(folder)):
        omp = C.WinDLL(str(folder / "q2/libomp.dll"))
        dll = C.CDLL(str(folder / binary))
        dll.omp_forwarder = omp
        # GGML's plugin loader uses LoadLibrary. Preload by absolute path so
        # the plugin can resolve its own CUDA runtime even in a Python venv.
        dll.cuda_plugin = C.CDLL(str(folder / "ggml-cuda.dll"))
    ptr, integer, size, data = C.c_void_p, C.c_int, C.c_size_t, C.c_char_p
    dll.q2_error.argtypes, dll.q2_error.restype = [], data
    dll.q2_open.argtypes = [data, integer, integer, C.POINTER(ptr)]
    dll.q2_size.argtypes = [ptr, integer, integer, integer, size, C.POINTER(size)]
    dll.q2_weight.argtypes = [ptr, integer, integer, integer, data, size, C.POINTER(ptr), C.POINTER(size)]
    dll.q2_linear.argtypes = [ptr, ptr, integer, ptr, ptr, ptr]
    dll.q2_decode.argtypes = [integer, integer, integer, data, size, ptr]
    for f in (dll.q2_close, dll.q2_free):
        f.argtypes, f.restype = [ptr], None
    return dll


class Backend:
    """Single backend owns its weights. Closing also frees outstanding weights."""
    binary = "q2_bridge.dll"
    def __init__(self, folder, device, threads=8):
        if device not in ("cpu", "cuda:0") or not 1 <= threads <= 64:
            raise ValueError("Expected CPU or CUDA:0 and 1..64 threads")
        self.device = torch.device(device)
        self.lock = RLock()
        self.weights = set()
        self.ptr = C.c_void_p()
        self.gpu = device != "cpu"
        if self.gpu:
            torch.cuda.init()
            if torch.cuda.current_device() != 0:
                raise ValueError("Only CUDA:0 supported")
        self.lib = library(folder, self.binary)
        with os.add_dll_directory(str(Path(folder).resolve())):
            self.check(self.lib.q2_open(str(Path(folder).resolve()).encode(), self.gpu, threads,
                                        C.byref(self.ptr)))

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.q2_error().decode(errors="replace"))

    def live(self):
        if not self.ptr:
            raise RuntimeError("Closed GGML backend")
        if self.gpu and torch.cuda.current_device() != 0:
            raise RuntimeError("Wrong CUDA device")

    @staticmethod
    def shape(dtype, k, packed):
        _, block, size = TYPES[dtype]
        if not isinstance(packed, bytes) or not 1 <= k <= 16384 or k % block:
            raise ValueError("Invalid packed matrix")
        n, more = divmod(len(packed), k // block * size)
        if more or not 1 <= n <= 248320:
            raise ValueError("Invalid packed length")
        return n

    def decode(self, dtype, k, packed):
        with self.lock:
            self.live()
            n = self.shape(dtype, k, packed)
            if n*k > 16*1024**2:
                raise ValueError("Decode by row tiles")
            out = torch.empty((n, k), dtype=torch.float32, device="cpu")
            self.check(self.lib.q2_decode(dtype, k, n, packed, len(packed), out.data_ptr()))
            return out

    def allocation(self, t):
        with self.lock:
            self.live()
            size = C.c_size_t()
            rows = t.dims[1] if len(t.dims) > 1 else 1
            self.check(self.lib.q2_size(self.ptr, t.type, t.dims[0], rows, t.size, C.byref(size)))
            return size.value

    def upload(self, dtype, k, packed):
        with self.lock:
            self.live()
            n = self.shape(dtype, k, packed)
            ptr, size = C.c_void_p(), C.c_size_t()
            self.check(self.lib.q2_weight(self.ptr, dtype, k, n, packed, len(packed),
                                          C.byref(ptr), C.byref(size)))
            item = Matrix(self, ptr, n, k, size.value)
            self.weights.add(item)
            return item

    def close(self):
        with self.lock:
            for w in tuple(self.weights):
                w.close()
            if self.ptr:
                self.lib.q2_close(self.ptr)
                self.ptr = None

    def __enter__(self):
        self.live()
        return self

    def __exit__(self, *args):
        self.close()


class Matrix:
    def __init__(self, backend, ptr, n, k, size):
        self.backend, self.ptr = backend, ptr
        self.n, self.k, self.allocated = n, k, size

    def __call__(self, x):
        b = self.backend
        with b.lock:
            b.live()
            if self not in b.weights:
                raise RuntimeError("Closed matrix")
            if (x.device != b.device or x.dtype != torch.float32 or x.requires_grad
                    or not x.is_contiguous() or x.ndim != 2 or x.shape[1] != self.k
                    or not 1 <= x.shape[0] <= 128):
                raise ValueError("Expected contiguous inference FP32 [1..128, K] on the backend device")
            y = x.new_empty((x.shape[0], self.n))
            stream = torch.cuda.current_stream().cuda_stream if b.gpu else None
            self.backend.check(b.lib.q2_linear(b.ptr, self.ptr, len(x), x.data_ptr(), y.data_ptr(), stream))
            return y

    def close(self):
        with self.backend.lock:
            if self in self.backend.weights:
                self.backend.lib.q2_free(self.ptr)
                self.ptr = None
                self.backend.weights.remove(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
