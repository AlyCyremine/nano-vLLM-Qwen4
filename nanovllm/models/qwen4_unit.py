"""Single-slot Qwen4 blk.0..3 inference with transactional state updates."""
from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import Callable

import torch

from nanovllm.layers.hyper_connection import HyperConnection, hc_combine, hc_init
from nanovllm.layers.ple import PLEState, Qwen4PLE
from nanovllm.layers.qsa import QSAState, Qwen4QSA
from nanovllm.layers.qwen4_gdn import GDNState, Qwen4GDN
from nanovllm.layers.qwen4_moe import Qwen4MoE, route, shared
from nanovllm.weights.grouped import ExpertLayer


@dataclass
class Qwen4UnitState:
    gdn: dict[int, GDNState]
    ple: PLEState
    qsa: QSAState
    seq_len: int = 0

    def reset(self):
        for layer in self.gdn.values():
            layer.reset()
        self.ple.reset()
        self.qsa.reset()
        self.seq_len = 0

    def clone(self):
        return Qwen4UnitState({i: s.clone() for i, s in self.gdn.items()},
                              self.ple.clone(), self.qsa.clone(), self.seq_len)

    def _publish(self, work):
        # Swap ownership in one operation. No fallible tensor writes to the live slot.
        self.__dict__ = work.__dict__

    def copy_from(self, other):
        if (self.gdn.keys() != other.gdn.keys() or self.qsa.cfg != other.qsa.cfg
                or self.ple.conv_state.shape != other.ple.conv_state.shape
                or self.ple.conv_state.device != other.ple.conv_state.device
                or self.qsa.k_cache.device != other.qsa.k_cache.device
                or other.seq_len != other.qsa.seq_len
                or not 0 <= other.seq_len <= self.qsa.cfg.max_seq_len):
            raise ValueError("Incompatible four-layer states")
        for i, layer in self.gdn.items():
            source = other.gdn[i]
            if (layer.conv_state.shape != source.conv_state.shape
                    or layer.recurrent_state.shape != source.recurrent_state.shape
                    or layer.conv_state.device != source.conv_state.device):
                raise ValueError("Incompatible GDN states")
        self._publish(other.clone())


@dataclass
class Qwen4Block:
    hc_attn: HyperConnection
    mixer: Qwen4GDN | Qwen4QSA
    hc_ffn: HyperConnection
    moe: Callable
    ple: Qwen4PLE | None = None


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def _routed_moe(moe, x, fixed, cancel):
    logits = None
    if fixed is None:
        logits, ids, prob = route(x, moe.router)
    else:
        ids, prob = fixed
        if (ids.shape != (len(x), 8) or prob.shape != ids.shape
                or ids.dtype != torch.int32 or prob.dtype != torch.float32
                or not torch.isfinite(prob).all() or (prob < 0).any()
                or not torch.allclose(prob.sum(1), prob.new_ones(len(x)), atol=1e-5)):
            raise ValueError("Invalid fixed Top-8 routes")
    _, common = shared(moe.resident, moe.layer, x)
    y, stats = moe.experts(x.cpu(), ids.cpu().contiguous(), prob.cpu().contiguous(), cancel)
    return common + y.to(x.device), stats, (ids, prob), logits


class Qwen4FourLayerUnit:
    def __init__(self, embed_fn, hc_count, blocks):
        self.blocks = tuple(blocks)
        if (len(self.blocks) != 4 or not callable(embed_fn)
                or type(hc_count) is not int or hc_count < 2):
            raise ValueError("Expected embedding, multiple HC streams and four blocks")
        if any((block.ple is not None) != (i == 1) for i, block in enumerate(self.blocks)):
            raise ValueError("Expected PLE at blk.1 only")
        if self.blocks[1].ple.cfg.hc_count != hc_count:
            raise ValueError("Inconsistent PLE stream count")
        self.embed_fn = embed_fn
        self.hc_count = hc_count
        self._handles = ExitStack()
        self._store = None
        self._closed = False

    @classmethod
    def from_resident(cls, store, resident, cpu_backend, *, max_seq_len=1024,
                      kv_dtype=torch.float16):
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

        blocks = []
        with ExitStack() as handles:
            for i in range(4):
                prefix = f"blk.{i}.hc_"
                experts = handles.enter_context(ExpertLayer(store, cpu_backend, i, budget=0))
                if i == 3:
                    mixer = Qwen4QSA.from_resident(resident, layer=i, max_seq_len=max_seq_len,
                                                  kv_dtype=kv_dtype)
                else:
                    mixer = Qwen4GDN.from_resident(resident, i)
                blocks.append(Qwen4Block(connection(prefix + "attn_"), mixer,
                                         connection(prefix + "ffn_"), Qwen4MoE(resident, experts),
                                         ple if i == 1 else None))
            unit = cls(embed, ple.cfg.hc_count, blocks)
            unit._store = store
            unit._handles = handles.pop_all()
            return unit

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Four-layer unit is closed")
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._closed = True
        self.blocks = ()
        self.embed_fn = None
        self._store = None
        self._handles.close()

    def new_state(self, device=None):
        if self._closed:
            raise RuntimeError("Four-layer unit is closed")
        ple = self.blocks[1].ple
        qsa = self.blocks[3].mixer
        target = torch.device(device) if device is not None else ple.device
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        if target != ple.device or target != qsa.attn_q_norm.device:
            raise ValueError("State device must match the unit weights")
        gdn = {i: self.blocks[i].mixer.new_state() for i in range(3)}
        return Qwen4UnitState(gdn, PLEState.zeros(ple.cfg, target), QSAState.zeros(qsa.cfg, target))

    @torch.no_grad()
    def forward(self, token_ids, state, *, cancel=None, record_nodes=False, profile=False,
                gdn_mode="auto", chunk_size=64, record_routes=False, fixed_routes=None):
        """Return residual [T, HC, D], then requested nodes, profile and routes in that order.

        Routes map layer indices to (int32 ids, float32 probabilities), each [T, 8].
        Passing that mapping as fixed_routes bypasses routing for all four layers.
        Recording both nodes and free routes also exposes each router's logits.

        Each transaction accepts 1..128 tokens. Split longer inputs at the caller
        so that each recorded QSA mask has one unambiguous cache extent.
        """
        if self._closed:
            raise RuntimeError("Four-layer unit is closed")
        ids = torch.as_tensor(token_ids)
        if (ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64)
                or not 1 <= len(ids) <= 128 or (ids < 0).any()):
            raise ValueError("Expected 1..128 nonnegative integer token IDs per call")
        if (type(state.seq_len) is not int or state.seq_len != state.qsa.seq_len or state.seq_len < 0
                or state.seq_len + len(ids) > state.qsa.cfg.max_seq_len):
            raise ValueError("Inconsistent or excessive sequence length")
        _check_cancel(cancel)
        device = state.qsa.k_cache.device
        nodes = {}
        routes = {}
        if fixed_routes is not None and (not isinstance(fixed_routes, dict)
                                         or fixed_routes.keys() != {0, 1, 2, 3}
                                         or any(value is None for value in fixed_routes.values())):
            raise ValueError("Expected fixed routes for all four layers")
        timings = dict(embed_ms=0., ple_ms=0., hc_ms=0., gdn_ms=0., qsa_ms=0.,
                       moe_ms=0., moe_stats=[])
        store = self._store
        reads = store.ple_reads if store else 0
        size = store.read_bytes if store else 0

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

        start = clock() if profile else None
        work = state.clone()
        embed = measure("embed_ms", self.embed_fn, ids)
        if embed.shape != (len(ids), self.blocks[1].ple.cfg.hidden_size) or embed.device != device:
            raise ValueError("Invalid embedding shape or device")
        hidden = measure("hc_ms", hc_init, embed, self.hc_count)
        if record_nodes:
            nodes.update({"model.input_embed": embed, "hc_init": hidden})
        for i, block in enumerate(self.blocks):
            _check_cancel(cancel)
            if block.ple is not None:
                result = measure("ple_ms", block.ple.forward, ids, hidden, work.ple,
                                 return_intermediates=record_nodes)
                if record_nodes:
                    hidden, trace = result
                    nodes["ple_embd"] = trace.pop("ple_emb")
                    nodes.update({f"{name}-1": value for name, value in trace.items()})
                else:
                    hidden = result

            x, inject = measure("hc_ms", block.hc_attn.mix, hidden)
            if i < 3:
                y = measure("gdn_ms", block.mixer.forward, x, work.gdn[i],
                            mode=gdn_mode, chunk_size=chunk_size)
            else:
                y = measure("qsa_ms", block.mixer.forward, x, work.qsa,
                            return_intermediates=record_nodes)
                if record_nodes:
                    y, trace = y
                    nodes.update({f"{name}-3": value for name, value in trace.items()})
            if record_nodes and i < 2:
                nodes[f"hc_mixed-{i}-attn"] = x
                if i == 0:
                    nodes["linear_attn_out-0"] = y
            hidden = measure("hc_ms", hc_combine, hidden, y, inject)
            x, inject = measure("hc_ms", block.hc_ffn.mix, hidden)
            _check_cancel(cancel)
            if fixed_routes is None and not record_routes:
                y, stats = measure("moe_ms", block.moe, x.contiguous(), cancel=cancel)
            else:
                fixed = fixed_routes[i] if fixed_routes is not None else None
                y, stats, selection, logits = measure(
                    "moe_ms", _routed_moe, block.moe, x.contiguous(), fixed, cancel)
                if record_routes:
                    routes[i] = selection
                    if record_nodes and logits is not None:
                        nodes[f"router_logits-{i}"] = logits
            if profile:
                timings["moe_stats"].append(stats)
            hidden = measure("hc_ms", hc_combine, hidden, y, inject)
            if record_nodes:
                if i < 2:
                    nodes[f"hc_mixed-{i}-ffn"] = x
                    nodes[f"ffn_out-{i}"] = y
                nodes[f"l_last-{i}"] = hidden

        work.seq_len += len(ids)
        if work.seq_len != work.qsa.seq_len or not torch.isfinite(hidden).all():
            raise ValueError("Invalid four-layer result")
        outputs = [hidden]
        if record_nodes:
            outputs.append(nodes)
        if profile:
            timings.update(ple_reads=store.ple_reads - reads if store else 0,
                           store_read_bytes=store.read_bytes - size if store else 0,
                           total_ms=(clock() - start) * 1000)
            outputs.append(timings)
        if record_routes:
            outputs.append(routes)
        result = tuple(outputs) if len(outputs) > 1 else hidden
        _check_cancel(cancel)
        state._publish(work)
        return result
