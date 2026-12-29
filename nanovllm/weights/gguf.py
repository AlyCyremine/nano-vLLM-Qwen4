"""GGUF v3 reader for this model's 13 encodings. Dimensions use GGML order."""
from dataclasses import dataclass
from math import prod
import struct

# type ID -> (name, elements per block, stored bytes)
TYPES = {
    0: ("F32", 1, 4), 30: ("BF16", 1, 2), 8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
}


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple[int, ...]
    type: int
    offset: int
    part: int

    @property
    def dtype(self):
        return TYPES[self.type][0]

    @property
    def stride(self):
        _, count, size = TYPES[self.type]
        return self.dims[0] // count * size

    @property
    def size(self):
        return prod(self.dims[1:]) * self.stride

    @property
    def expert_stride(self):
        return self.stride * self.dims[1] if len(self.dims) == 3 else None


def validate_directory(tensors, data_bytes, alignment):
    if alignment != 32:
        raise ValueError("Expected 32-byte GGUF alignment")
    names = set()
    end = 0
    for t in sorted(tensors, key=lambda x: x.offset):
        if not t.name or t.name in names:
            raise ValueError(f"Duplicate or empty name: {t.name}")
        names.add(t.name)
        if t.type not in TYPES:
            raise ValueError(f"Unknown type: {t.name}")
        if not 1 <= len(t.dims) <= 3 or min(t.dims) < 1 or t.dims[0] % TYPES[t.type][1]:
            raise ValueError(f"Invalid block or dimensions: {t.name}")
        if t.offset < end or t.offset % alignment or t.offset + t.size > data_bytes:
            raise ValueError(f"Invalid offset or extent: {t.name}")
        end = t.offset + t.size


def parse(header, size, part):
    """Only the bounded header is read. Never walk tokenizer strings beyond it."""
    cursor = 0

    def take(n):
        nonlocal cursor
        if n > len(header) - cursor:
            raise ValueError("Truncated GGUF header")
        cursor += n
        return header[cursor-n:cursor]

    def scalar(fmt):
        return struct.unpack("<"+fmt, take(struct.calcsize("<"+fmt)))[0]

    def string():
        return take(scalar("Q")).decode("utf8")

    def value(code):
        formats = "BbHhIif?__Qqd"
        if code == 8:
            return string()
        if code == 9:
            sub, count = scalar("I"), scalar("Q")
            if sub == 9 or sub >= len(formats) or count > len(header):
                raise ValueError("Unsupported GGUF array")
            if sub == 8:
                for _ in range(count):
                    take(scalar("Q"))
                return None
            fmt = formats[sub]
            data = take(count * struct.calcsize("<" + fmt))
            if count > 64:
                return None
            return struct.unpack(f"<{count}{fmt}", data)
        if code >= len(formats):
            raise ValueError("Unsupported metadata type")
        return scalar(formats[code])

    if take(4) != b"GGUF" or scalar("I") != 3:
        raise ValueError("Expected GGUF v3")
    count, nmeta = scalar("Q"), scalar("Q")
    if not 1 <= count <= 912 or nmeta > 1024:
        raise ValueError("Invalid GGUF counts")
    meta = {}
    for _ in range(nmeta):
        key = string()
        if key in meta:
            raise ValueError("Duplicate metadata key")
        meta[key] = value(scalar("I"))
    tensors = []
    for _ in range(count):
        name, nd = string(), scalar("I")
        if not 1 <= nd <= 3:
            raise ValueError("Invalid rank")
        dims = tuple(scalar("Q") for _ in range(nd))
        tensors.append(Tensor(name, dims, scalar("I"), scalar("Q"), part))
    alignment = meta.get("general.alignment", 32)
    if (cursor+31)//32*32 != len(header):
        raise ValueError("Unexpected GGUF data start")
    validate_directory(tensors, size-len(header), alignment)
    return meta, tensors
