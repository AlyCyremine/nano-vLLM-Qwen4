"""Synchronous token selection on the caller's CUDA stream."""
import ctypes as C
import hashlib
import os
from pathlib import Path
import subprocess
from threading import RLock

import torch


def _default_dir():
    repo = Path(__file__).resolve().parents[2]
    relative = Path("runtime/b13735/win")
    for root in (repo.parent, repo):
        if (root / relative / "q9_ops.dll").is_file():
            return root / relative
    common = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        text=True).strip()
    return Path(common).parent.parent / relative


def _check(rc):
    if rc:
        raise RuntimeError(f"Q9 finite argmax failed ({rc})")


class Q9Ops:
    def __init__(self, dll_dir=None, *, dll_path=None, expected_sha256=None):
        if dll_path is not None and dll_dir is not None:
            raise ValueError("Specify either dll_dir or dll_path")
        if dll_path is None:
            dll_path = (Path(dll_dir) if dll_dir is not None else _default_dir()) / "q9_ops.dll"
        self.dll_path = Path(dll_path).resolve(strict=True)
        self.sha256 = hashlib.sha256(self.dll_path.read_bytes()).hexdigest()
        if expected_sha256 is not None and self.sha256 != str(expected_sha256).lower():
            raise ValueError("Q9 DLL SHA-256 mismatch")
        self._lock = RLock()
        self._size = None
        self._lib = lib = C.CDLL(str(self.dll_path))
        try:
            lib.q9_ops_abi_version.argtypes = []
            lib.q9_ops_abi_version.restype = C.c_uint32
            if lib.q9_ops_abi_version() != 1:
                raise RuntimeError("Unsupported Q9 ABI version")
            lib.q9_finite_argmax_workspace_bytes.argtypes = [
                C.c_int64, C.POINTER(C.c_int32), C.POINTER(C.c_size_t)]
            lib.q9_finite_argmax_workspace_bytes.restype = C.c_int32
            lib.q9_finite_argmax_f32.argtypes = [
                C.c_void_p, C.c_int64, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p]
            lib.q9_finite_argmax_f32.restype = C.c_int32
        except BaseException:
            self.close()
            raise

    def close(self):
        with self._lock:
            lib, self._lib = self._lib, None
            if lib is not None and os.name == "nt":
                from _ctypes import FreeLibrary
                FreeLibrary(lib._handle)

    def workspace_bytes(self, n):
        if type(n) is not int or not 0 < n < 2**63:
            raise ValueError("Expected positive int64 length")
        with self._lock:
            if self._lib is None:
                raise RuntimeError("Q9 DLL closed")
            if self._size is None or self._size[0] != n:
                blocks, size = C.c_int32(), C.c_size_t()
                _check(self._lib.q9_finite_argmax_workspace_bytes(n, C.byref(blocks), C.byref(size)))
                self._size = n, size.value
            return self._size[1]

    def finite_argmax_f32(self, logits, *, workspace=None, out_dev=None, out_cpu=None) -> tuple[int, bool]:
        if (not isinstance(logits, torch.Tensor) or not logits.is_cuda or logits.dtype != torch.float32
                or logits.ndim != 1 or not logits.is_contiguous() or not logits.numel() or logits.is_neg()):
            raise ValueError("Expected nonempty contiguous 1D CUDA float32 logits")
        device, n = logits.device, logits.numel()
        with self._lock, torch.cuda.device(device):
            needed = self.workspace_bytes(n)
            if workspace is None:
                workspace = torch.empty(needed, dtype=torch.uint8, device=device)
            if out_dev is None:
                out_dev = torch.empty(2, dtype=torch.int64, device=device)
            if out_cpu is None:
                out_cpu = torch.empty(2, dtype=torch.int64, device="cpu", pin_memory=True)
            if (not isinstance(workspace, torch.Tensor) or workspace.device != device
                    or workspace.dtype != torch.uint8 or not workspace.is_contiguous()
                    or workspace.numel() < needed or workspace.data_ptr() % 16):
                raise ValueError("Invalid Q9 workspace")
            for out, expected in ((out_dev, device), (out_cpu, torch.device("cpu"))):
                if (not isinstance(out, torch.Tensor) or out.device != expected or out.dtype != torch.int64
                        or out.shape != (2,) or not out.is_contiguous() or out.is_neg()):
                    raise ValueError("Expected contiguous int64[2] output on correct device")
            if not out_cpu.is_pinned():
                raise ValueError("Expected pinned CPU output")
            x, w, y = logits.data_ptr(), workspace.data_ptr(), out_dev.data_ptr()
            if ((x < w + needed and w < x + 4*n) or (x < y + 16 and y < x + 4*n)
                    or (w < y + 16 and y < w + needed)):
                raise ValueError("Overlapping Q9 buffers")
            stream = torch.cuda.current_stream(device).cuda_stream
            _check(self._lib.q9_finite_argmax_f32(x, n, w, workspace.numel(), y, stream))
            out_cpu.copy_(out_dev)
            return int(out_cpu[0].item()), bool(out_cpu[1].item())

    def finite_argmax_token(self, logits, **buffers):
        token, finite = self.finite_argmax_f32(logits, **buffers)
        if not finite:
            raise ValueError("Non-finite Qwen4 output")
        return token


def load_q9_ops(dll_dir=None, *, dll_path=None, expected_sha256=None):
    return Q9Ops(dll_dir, dll_path=dll_path, expected_sha256=expected_sha256)
