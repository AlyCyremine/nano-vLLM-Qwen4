"""Pinned Q1 pair. Expose only checked ranges of the original read-only maps."""
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import mmap
from pathlib import Path

from .gguf import parse

REV = "5b8788d17dd22efd7ba0b78c05ac2d02ce35a121"
LOCK = (
    (15537914144, 11006752, "c6cae00e0cb7e9beeebf26ef4a2594c0a865d6f9049b4c458a2c7b61900a0645",
     "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
    (21760487616, 192, "226b6ae0b9780925b83ab05b8cf5c8c0904d294226e58f426f529549d3bcd0fb",
     "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
)
PLE = "per_layer_token_embd.weight"
SPLITS = {
    "ssm_beta_alpha.weight": (("beta", 32), ("alpha", 32)),
    "attn_qkv_gate.weight": (("qkv", 8192), ("z", 4096)),
    "down_inject.weight": (("lowrank", 256), ("inject", 4)),
}


def placement(name):
    if name.startswith("blk.40."):
        return "skip-mtp"
    if name in ("token_embd.weight", PLE):
        return "lookup"
    if "_exps." in name:
        return "cpu-expert"
    return "cuda"


def layout(t):
    for suffix, splits in SPLITS.items():
        if t.name.endswith(suffix):
            start, parts = 0, {}
            for name, width in splits:
                parts[name] = (start, width)
                start += width
            if start != t.dims[1]:
                raise ValueError(f"Incorrect fused width: {t.name}")
            return parts
    return {}


def verify_file(f, expected):
    f.seek(0)
    if hashlib.file_digest(f, "sha256").hexdigest() != expected:
        raise ValueError(f"Wrong file hash: {f.name}")


def dequantize_q8_0(raw: bytes, width: int):
    """Decode complete Q8_0 rows into an owned CPU FP32 tensor."""
    import numpy as np
    import torch

    if type(width) is not int or width <= 0 or width % 32:
        raise ValueError("Q8_0 width must be a positive multiple of 32")
    if len(raw) % (width // 32 * 34):
        raise ValueError("Incomplete Q8_0 row")
    blocks = np.frombuffer(raw, dtype=[("scale", "<f2"), ("values", "i1", 32)])
    values = blocks["values"] * blocks["scale"].astype(np.float32)[:, None]
    return torch.from_numpy(values.reshape(len(raw) // (width // 32 * 34), width))


class WeightStore:
    """Closed by the caller. Slices are owned copies, safe after unmapping."""
    def __init__(self, folder, *, rehash=True):
        self.stack = ExitStack()
        self.tensors, self.maps = {}, []
        self.read_bytes = 0
        self.ple_reads = 0
        self.leases = 0
        folder = Path(folder)
        lock = json.loads((folder / "verified.json").read_text(encoding="utf8"))
        if (lock["revision"] != REV or len(lock["files"]) != 2 or
                lock["repo"] != "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"):
            raise ValueError("Wrong model lock")
        try:
            files = []
            for i, (size, head, header_sha, sha) in enumerate(LOCK):
                name = f"Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-{i+1:05d}-of-00002.gguf"
                entry = lock["files"][i]
                if (entry["file"], entry["bytes"], entry["sha256"]) != (name, size, sha):
                    raise ValueError(f"Wrong file lock: {name}")
                f = self.stack.enter_context((folder / name).open("rb"))
                if f.seek(0, 2) != size:
                    raise ValueError(f"Wrong file size: {name}")
                f.seek(0)
                header = f.read(head)
                meta, entries = parse(header, size, i)
                if (meta.get("split.no"), meta.get("split.count"), meta.get("split.tensors.count"),
                        len(entries)) != (i, 2, 912, (911, 1)[i]):
                    raise ValueError("Wrong split metadata")
                if hashlib.sha256(header).hexdigest() != header_sha:
                    raise ValueError(f"Changed directory, missing tensor or wrong type: {name}")
                if i == 0:
                    self.meta = meta
                for t in entries:
                    if t.name in self.tensors or (t.name == PLE) != (i == 1):
                        raise ValueError(f"Wrong shard or duplicate: {t.name}")
                    layout(t)
                    self.tensors[t.name] = t
                files.append(f)
            for i, f in enumerate(files):
                if rehash:
                    verify_file(f, LOCK[i][3])
                self.maps.append(self.stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)))
        except BaseException:
            self.close()
            raise

    def ple_config(self):
        from nanovllm.layers.ple import PLEConfig

        meta = self.meta
        prefix = "qwen4exp."
        try:
            layers = meta[prefix + "ple.layers"]
            if layers != (1,) or type(layers[0]) is not int:
                raise ValueError("Expected PLE at blk.1")
            cfg = PLEConfig(
                ngram_size=meta[prefix + "ple.ngram_size"],
                heads_per_ngram=meta[prefix + "ple.heads_per_ngram"],
                conv_kernel=meta[prefix + "ple.conv_kernel"],
                eos_token_id=meta[prefix + "ple.eos_token_id"],
                head_dim=meta[prefix + "embedding_length_per_layer_input"],
                hc_count=meta[prefix + "hyper_connection.count"],
                hidden_size=meta[prefix + "embedding_length"],
                multipliers=meta[prefix + "ple.layer_multipliers"],
                head_offsets=meta[prefix + "ple.head_offsets"],
                head_vocab_sizes=meta[prefix + "ple.head_vocab_sizes"],
                eps=meta[prefix + "attention.layer_norm_rms_epsilon"],
            )
        except KeyError as exc:
            raise ValueError(f"Missing PLE metadata: {exc}") from exc
        table = self.tensors[PLE]
        if (table.dtype != "Q8_0" or len(table.dims) != 2 or table.dims[0] != cfg.head_dim
                or any(o + n > table.dims[1] for o, n in zip(cfg.head_offsets, cfg.head_vocab_sizes))):
            raise ValueError("PLE metadata disagrees with embedding table")
        return cfg

    ple_params = ple_config

    def describe(self):
        for t in self.tensors.values():
            role = placement(t.name)
            parts = layout(t)
            yield dict(**asdict(t), dtype=t.dtype, file_offset=LOCK[t.part][1]+t.offset,
                       bytes=t.size, row_bytes=t.stride, expert_bytes=t.expert_stride,
                       role=role, slices=parts, action="ignore: MTP disabled" if role == "skip-mtp"
                       else "split rows" if parts else "direct")

    def rows(self, name, start, count=1, *, expert=None, section=None):
        t = self.tensors[name]
        nrows = t.dims[1] if len(t.dims) > 1 else 1
        base = LOCK[t.part][1] + t.offset
        if t.expert_stride:
            if type(expert) is not int or not 0 <= expert < t.dims[2]:
                raise IndexError("Invalid expert")
            base += t.expert_stride * expert
        elif expert is not None:
            raise ValueError("Not an expert tensor")
        if section is not None:
            first, nrows = layout(t)[section]
            base += first * t.stride
        if type(start) is not int or type(count) is not int or start < 0 or count < 1 or start+count > nrows:
            raise IndexError("Invalid row span")
        if name == PLE and count > 16:
            raise ValueError("Fetch PLE by token, at most 16 rows")
        base += start * t.stride
        length = count * t.stride
        data = self.maps[t.part][base:base+length]
        self.read_bytes += length
        if name == PLE:
            self.ple_reads += count
        return data

    def lookup(self, name, indices):
        limit = {PLE: 128 * 16, "token_embd.weight": 128}.get(name, 0)
        if not 1 <= len(indices) <= limit or any(type(i) is not int for i in indices):
            raise ValueError("Bad lookup or batch exceeds 128 positions")
        unique = {i: self.rows(name, i) for i in dict.fromkeys(indices)}
        return b"".join(unique[i] for i in indices)

    def close(self):
        if self.leases:
            raise RuntimeError("Active expert views still reference the mapping")
        self.stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
