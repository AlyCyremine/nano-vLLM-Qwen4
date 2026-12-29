import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.spec_decoder import SpecStats, sample_with_probs, verify_draft_tokens
from nanovllm.layers.gated_delta_net import GatedDeltaNet
from nanovllm.layers.sampler import Sampler
from nanovllm.models.registry import build_model
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        self.text_config = config.text_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self._exited = False
        self.spec_stats = SpecStats(config.num_speculative_tokens) if config.enable_mtp else None

        if self.world_size > 1:
            dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(config.model_dtype)
        torch.set_default_device("cuda")
        self.model = build_model(config)
        self.weight_load_stats = load_model(self.model, config.model, strict=True)
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self._exited:
            return
        self._exited = True
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager and hasattr(self, "graphs"):
            del self.graphs, self.graph_pool
        for attr in (
            "kv_cache",
            "conv_states",
            "recurrent_states",
            "verify_conv_states",
            "verify_recurrent_states",
            "model",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        # Warmup target forward path only (state pool & KV cache not allocated yet)
        input_ids, positions = self.prepare_prefill(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, True)
        if self.rank == 0:
            _ = self.sampler(logits, temperatures)
        reset_context()
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        text_cfg = config.text_config

        # 1. Allocate hybrid linear-attention state pool (+ verify intermediate state pool when MTP enabled).
        gdn_modules = [m for m in self.model.modules() if isinstance(m, GatedDeltaNet)]
        if gdn_modules:
            num_slots = config.max_num_state_slots
            first_gdn = gdn_modules[0]
            self.conv_states = torch.zeros(
                len(gdn_modules),
                num_slots,
                first_gdn.conv_dim,
                first_gdn.conv_kernel_size - 1,
                dtype=config.model_dtype,
            )
            self.recurrent_states = torch.zeros(
                len(gdn_modules),
                num_slots,
                first_gdn.num_v_heads,
                first_gdn.head_k_dim,
                first_gdn.head_v_dim,
                dtype=torch.float32,
            )
            if config.enable_mtp:
                num_verify_steps = config.num_speculative_tokens + 1
                self.verify_conv_states = torch.zeros(
                    len(gdn_modules),
                    num_slots,
                    num_verify_steps,
                    first_gdn.conv_dim,
                    first_gdn.conv_kernel_size - 1,
                    dtype=config.model_dtype,
                )
                self.verify_recurrent_states = torch.zeros(
                    len(gdn_modules),
                    num_slots,
                    num_verify_steps,
                    first_gdn.num_v_heads,
                    first_gdn.head_k_dim,
                    first_gdn.head_v_dim,
                    dtype=torch.float32,
                )
            for layer_id, module in enumerate(gdn_modules):
                module.conv_state = self.conv_states[layer_id]
                module.recurrent_state = self.recurrent_states[layer_id]
                if config.enable_mtp:
                    module.verify_conv_states = self.verify_conv_states[layer_id]
                    module.verify_recurrent_states = self.verify_recurrent_states[layer_id]

        # 2. Allocate paged KV cache for all full-attention layers (6 target + 1 MTP when enable_mtp=True).
        attn_modules = [
            m for m in self.model.modules() if hasattr(m, "k_cache") and hasattr(m, "v_cache")
        ]
        num_kv_layers = len(attn_modules)
        assert num_kv_layers > 0, "Model must have at least one Attention layer"

        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = text_cfg.num_key_value_heads // self.world_size
        head_dim = getattr(text_cfg, "head_dim", text_cfg.hidden_size // text_cfg.num_attention_heads)
        block_bytes = 2 * num_kv_layers * self.block_size * num_kv_heads * head_dim * config.model_dtype.itemsize
        available_bytes = int(total * config.gpu_memory_utilization - used - max(peak - current, 0))
        config.num_kvcache_blocks = available_bytes // block_bytes
        assert config.num_kvcache_blocks > 0, (
            f"Not enough GPU memory for KV cache (available={available_bytes}, block_bytes={block_bytes})"
        )
        self.kv_cache = torch.empty(
            2,
            num_kv_layers,
            config.num_kvcache_blocks,
            self.block_size,
            num_kv_heads,
            head_dim,
            dtype=config.model_dtype,
        )
        for layer_id, module in enumerate(attn_modules):
            module.k_cache = self.kv_cache[0, layer_id]
            module.v_cache = self.kv_cache[1, layer_id]

    def _slot_for_pos(self, seq: Sequence, pos: int) -> int:
        return seq.block_table[pos // self.block_size] * self.block_size + (pos % self.block_size)

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        state_slot_ids = []
        has_initial_state = []

        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            state_slot_ids.append(seq.state_slot)
            has_initial_state.append(start > 0 and seq.state_slot >= 0)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache or chunked prefill continuation
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        state_slot_ids_t = (
            torch.tensor(state_slot_ids, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
            if self.config.is_hybrid_model
            else None
        )
        has_initial_state_t = (
            torch.tensor(has_initial_state, dtype=torch.bool, pin_memory=True).cuda(non_blocking=True)
            if self.config.is_hybrid_model
            else None
        )
        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
            state_slot_ids=state_slot_ids_t,
            has_initial_state=has_initial_state_t,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        state_slot_ids = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(self._slot_for_pos(seq, len(seq) - 1))
            state_slot_ids.append(seq.state_slot)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        state_slot_ids_t = (
            torch.tensor(state_slot_ids, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
            if self.config.is_hybrid_model
            else None
        )
        set_context(
            False,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            state_slot_ids=state_slot_ids_t,
        )
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def _run_mtp_sync(self, seqs: list[Sequence]) -> tuple[torch.Tensor, torch.Tensor]:
        """Sync each sequence's pending (tokens, target_hiddens) into MTP KV cache.

        Returns:
            last_mtp_hiddens: [B, hidden_size]
            draft0_logits:    [B, vocab_size]
        """
        mtp_ids = []
        mtp_pos = []
        mtp_hids = []
        cu_q = [0]
        cu_k = [0]
        max_q = 0
        max_k = 0
        slot_mapping = []

        for seq in seqs:
            toks = seq.mtp_pending_tokens
            hids = seq.mtp_pending_hiddens
            assert toks and hids is not None and len(toks) == hids.shape[0]
            m = len(toks)
            start = seq.mtp_cached_tokens
            end = start + m
            mtp_ids.extend(toks)
            mtp_pos.extend(range(start, end))
            mtp_hids.append(hids)
            cu_q.append(cu_q[-1] + m)
            cu_k.append(cu_k[-1] + end)
            max_q = max(max_q, m)
            max_k = max(max_k, end)
            for p in range(start, end):
                slot_mapping.append(self._slot_for_pos(seq, p))

        block_tables = self.prepare_block_tables(seqs) if cu_k[-1] > cu_q[-1] else None
        mtp_ids_t = torch.tensor(mtp_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        mtp_pos_t = torch.tensor(mtp_pos, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        mtp_hids_t = torch.cat(mtp_hids, dim=0)
        cu_q_t = torch.tensor(cu_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_k_t = torch.tensor(cu_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping_t = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        set_context(
            True,
            cu_seqlens_q=cu_q_t,
            cu_seqlens_k=cu_k_t,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            slot_mapping=slot_mapping_t,
            block_tables=block_tables,
            return_all_logits=False,
        )
        mtp_out = self.model.forward_mtp(mtp_ids_t, mtp_pos_t, mtp_hids_t)
        draft0_logits = self.model.compute_logits(mtp_out)
        last_indices = cu_q_t[1:].long() - 1
        last_mtp_hiddens = mtp_out[last_indices].contiguous()
        reset_context()

        for seq in seqs:
            seq.mtp_cached_tokens += len(seq.mtp_pending_tokens)
            seq.mtp_pending_tokens.clear()
            seq.mtp_pending_hiddens = None

        return last_mtp_hiddens, draft0_logits

    @torch.inference_mode()
    def _run_prefill_with_mtp(self, seqs: list[Sequence]) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        context = get_context()
        cu_q_list = context.cu_seqlens_q.tolist()

        hidden_states = self.model(input_ids, positions)
        logits = self.model.compute_logits(hidden_states)
        token_ids = self.sampler(logits, temperatures).tolist()
        reset_context()

        chunk_sync_seqs: list[Sequence] = []
        for i, seq in enumerate(seqs):
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seq_h = hidden_states[cu_q_list[i] : cu_q_list[i + 1]].detach().clone()

            if end < seq.num_tokens:
                # Intermediate chunked prefill: next token at index `end` is already known in prompt.
                seq.mtp_pending_tokens = list(seq[start + 1 : end + 1])
                seq.mtp_pending_hiddens = seq_h
                chunk_sync_seqs.append(seq)
            else:
                # Final prefill chunk: pair [x_{start+1}..x_{L-1}, y_L] with target hiddens [h_{start}..h_{L-1}].
                seq.mtp_pending_tokens = list(seq[start + 1 : end]) + [token_ids[i]]
                seq.mtp_pending_hiddens = seq_h

        if chunk_sync_seqs:
            self._run_mtp_sync(chunk_sync_seqs)

        return token_ids

    @torch.inference_mode()
    def _run_speculative_decode(self, seqs: list[Sequence]) -> list[list[int]]:
        bs = len(seqs)
        k_eff = min(s.num_scheduled_tokens for s in seqs) - 1

        if k_eff <= 0:
            # One request has just one token left. Keep the other requests' draft
            # caches aligned so that they can resume speculation on the next step.
            self._run_mtp_sync(seqs)
            input_ids, positions = self.prepare_decode(seqs)
            temperatures = self.prepare_sample(seqs)
            hidden = self.model(input_ids, positions)
            logits = self.model.compute_logits(hidden)
            toks = self.sampler(logits, temperatures).tolist()
            reset_context()
            for i, seq in enumerate(seqs):
                seq.mtp_pending_tokens = [toks[i]]
                seq.mtp_pending_hiddens = hidden[i:i + 1].detach().clone()
            return [[t] for t in toks]

        temperatures = self.prepare_sample(seqs)
        need_probs = bool(torch.any(temperatures > 1e-6).item())

        # --- Step 1: Sync confirmed Target hiddens/tokens into MTP KV cache & draft token #0 ---
        cur_hiddens, draft0_logits = self._run_mtp_sync(seqs)
        d0, q0 = sample_with_probs(draft0_logits, temperatures, return_probs=need_probs)

        draft_tokens_list = [d0]
        draft_probs_list = [q0] if need_probs else []

        # --- Step 2: Autoregressive MTP rollout for draft tokens #1 .. #(k_eff - 1) ---
        if k_eff > 1:
            block_tables_mtp = self.prepare_block_tables(seqs)
            cur_tokens = d0
            for step in range(1, k_eff):
                roll_pos = []
                roll_slots = []
                roll_ctx_lens = []
                for seq in seqs:
                    pos = seq.mtp_cached_tokens + (step - 1)
                    roll_pos.append(pos)
                    roll_slots.append(self._slot_for_pos(seq, pos))
                    roll_ctx_lens.append(seq.mtp_cached_tokens + step)

                roll_pos_t = torch.tensor(roll_pos, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
                roll_slots_t = torch.tensor(roll_slots, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
                roll_ctx_t = torch.tensor(roll_ctx_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

                set_context(
                    False,
                    slot_mapping=roll_slots_t,
                    context_lens=roll_ctx_t,
                    block_tables=block_tables_mtp,
                )
                cur_hiddens = self.model.forward_mtp(cur_tokens, roll_pos_t, cur_hiddens)
                draft_logits = self.model.compute_logits(cur_hiddens)
                reset_context()

                cur_tokens, q_step = sample_with_probs(draft_logits, temperatures, return_probs=need_probs)
                draft_tokens_list.append(cur_tokens)
                if need_probs:
                    draft_probs_list.append(q_step)

        draft_tokens = torch.stack(draft_tokens_list, dim=1)  # [B, k_eff]
        draft_probs = torch.stack(draft_probs_list, dim=1) if need_probs else None  # [B, k_eff, V]

        # --- Step 3: Target multi-token verify (L = k_eff + 1 tokens per sequence) ---
        L = k_eff + 1
        draft_cpu = draft_tokens.tolist()
        verify_ids = []
        verify_pos = []
        cu_q = [0]
        cu_k = [0]
        max_k = 0
        slot_mapping = []
        state_slot_ids = []

        for i, seq in enumerate(seqs):
            pos0 = seq.num_cached_tokens  # == len(seq) - 1
            verify_ids.append(seq.last_token)
            verify_ids.extend(draft_cpu[i])
            verify_pos.extend(range(pos0, pos0 + L))
            cu_q.append(cu_q[-1] + L)
            cu_k.append(cu_k[-1] + pos0 + L)
            max_k = max(max_k, pos0 + L)
            for p in range(pos0, pos0 + L):
                slot_mapping.append(self._slot_for_pos(seq, p))
            state_slot_ids.append(seq.state_slot)

        block_tables = self.prepare_block_tables(seqs)
        verify_ids_t = torch.tensor(verify_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        verify_pos_t = torch.tensor(verify_pos, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_q_t = torch.tensor(cu_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_k_t = torch.tensor(cu_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping_t = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        state_slots_t = torch.tensor(state_slot_ids, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        set_context(
            True,
            cu_seqlens_q=cu_q_t,
            cu_seqlens_k=cu_k_t,
            max_seqlen_q=L,
            max_seqlen_k=max_k,
            slot_mapping=slot_mapping_t,
            block_tables=block_tables,
            state_slot_ids=state_slots_t,
            return_all_logits=True,
            is_verify=True,
            num_verify_tokens=L,
        )
        target_hiddens = self.model(verify_ids_t, verify_pos_t)
        target_logits = self.model.compute_logits(target_hiddens)
        reset_context()

        target_hiddens = target_hiddens.view(bs, L, -1)
        target_logits = target_logits.view(bs, L, -1)

        # --- Step 4: Lossless verification + Zero-Replay GDN state commit ---
        accepted_counts, emitted_tokens = verify_draft_tokens(
            target_logits, draft_tokens, draft_probs, temperatures
        )
        if self.spec_stats is not None:
            self.spec_stats.record(accepted_counts, k_eff)

        slots_long = state_slots_t.long()
        acc_long = torch.tensor(accepted_counts, dtype=torch.long, device="cuda")
        self.conv_states[:, slots_long] = self.verify_conv_states[:, slots_long, acc_long]
        self.recurrent_states[:, slots_long] = self.verify_recurrent_states[:, slots_long, acc_long]

        # Stash exact verified (tokens, target_hiddens) for next round's MTP Sync
        for i, seq in enumerate(seqs):
            a = accepted_counts[i]
            seq.mtp_pending_tokens = list(emitted_tokens[i])
            seq.mtp_pending_hiddens = target_hiddens[i, : a + 1].detach().clone()

        return emitted_tokens

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int] | list[list[int]]:
        if self.config.enable_mtp:
            if is_prefill:
                return self._run_prefill_with_mtp(seqs)
            return self._run_speculative_decode(seqs)

        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        text_cfg = config.text_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, text_cfg.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
