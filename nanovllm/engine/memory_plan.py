"""Q2 static B, bounded single-sequence allocations. No legacy runner imports."""
from dataclasses import dataclass
from nanovllm.weights.manifest import placement

MIB = 1024**2


@dataclass(frozen=True)
class MemoryPlan:
    weights: int
    length: int = 1024
    reserve: int = 1280 * MIB

    @staticmethod
    def validate_length(length, max_length):
        if type(max_length) is not int or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        if type(length) is not int or not 1 <= length <= max_length:
            raise ValueError(f"Expected a single 1..{max_length} token sequence")

    @classmethod
    def for_store(cls, store, length=1024, backend=None, *, max_length: int = 1024):
        cls.validate_length(length, max_length)
        # Offline estimate only. Runtime uses the backend's actual padding policy.
        tensors = (t for t in store.tensors.values() if placement(t.name) == "cuda")
        return cls(sum(backend.allocation(t) if backend else (t.size+65535)//65536*65536
                       for t in tensors), length)

    @property
    def blocks(self):
        return (self.length + 255) // 256

    def pools(self):
        padded = self.blocks * 256
        return {
            "gdn": 30 * 32 * 128 * 128 * 4,
            "gdn_conv": 30 * 8192 * 3 * 4,
            "ple_conv": 8192 * 9 * 4,
            "kv": 10 * 2 * padded * 512 * 2,
            "index_k": 10 * padded * 256 * 2,
            "transfer": 2 * 2 * MIB,
        }

    def items(self):
        # Q2 first-cycle system delta exceeded packed buffers + pools by ~479 MiB.
        # Keep WDDM/backend allocation overhead distinct from the user reserve.
        return dict(reserve=self.reserve, weights=self.weights, **self.pools(),
                    rope=self.length*64*4, backend_allowance=640*MIB,
                    workspace_allowance=192*MIB, expert_cache=0)

    def require(self, free, host, commit):
        # This covers the Q2 resident load only. Q3+ must budget expert working sets.
        for name, value, floor in (("RAM", host, 6*MIB*1024), ("commit", commit, 5*MIB*1024)):
            if value < floor:
                raise MemoryError(f"{name}: need {floor}, available {value}")
        left = free
        for name, size in self.items().items():
            if size > left:
                raise MemoryError(f"CUDA {name}: need {size}, remaining {left}")
            left -= size
        return left


class Resident:
    """Q2 reservation and packed weights only. No attention or generation here."""
    def __init__(self, store, backend, host, commit, system_free, length=1024):
        import torch
        from nanovllm.layers.rotary_embedding import RotaryEmbedding

        if not backend.gpu:
            raise ValueError("Expected CUDA:0 backend")
        self.plan = MemoryPlan.for_store(store, length, backend)
        free = min(system_free, torch.cuda.mem_get_info(0)[0])
        self.plan.require(free, host, commit)
        self.weights, self.pools = {}, {}
        self.rope = None
        try:
            with torch.cuda.device(0):
                for name, size in self.plan.pools().items():
                    self.pools[name] = torch.zeros(size, dtype=torch.uint8, device="cuda:0")
                self.rope = RotaryEmbedding(256, 64, length, 10000000).to("cuda:0")
                for t in store.tensors.values():
                    if placement(t.name) != "cuda":
                        continue
                    if torch.cuda.mem_get_info(0)[0] < self.plan.reserve + t.size:
                        raise MemoryError(f"CUDA headroom lost before {t.name}")
                    n = t.dims[1] if len(t.dims) > 1 else 1
                    self.weights[t.name] = backend.upload(t.type, t.dims[0], store.rows(t.name, 0, n))
        except BaseException:
            self.close()
            raise

    def close(self):
        for w in self.weights.values():
            w.close()
        self.weights.clear()
        self.pools.clear()
        self.rope = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
