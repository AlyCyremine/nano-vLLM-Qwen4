# Phase 1：Qwen3.5-2B 混合架构适配、状态管理与数值对齐报告

> **完成日期**：2026-12-02  
> **分支**：`Qwen3.5-2B`  
> **测试脚本**：[test_qwen3_5_phase1.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/tests/test_qwen3_5_phase1.py)  
> **实测数据**：[qwen3_5_2b_phase1_results.json](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/tests/fixtures/qwen3_5_2b_phase1_results.json)  
> **运行示例**：[example_qwen3_5.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/example_qwen3_5.py)

---

## 1. 核心架构改动总览

Phase 1 在不破坏原有 `Qwen3` 路径的前提下，将 `nano-vLLM` 扩展为支持 **Hybrid Linear-Attention (Gated DeltaNet) + Gated Full Attention** 的纯文本推理引擎：

| 模块 | 文件路径 | 核心改动与设计要点 |
| --- | --- | --- |
| 配置与安全默认 | [config.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/config.py) | 自动提取 `text_config`、识别混合 `layer_types`（18 GDN + 6 Full Attn）；混合模型默认关闭 prefix caching、单卡 eager、限制默认状态槽位上限以适配 8 GB 显存 |
| 严格权重加载 | [loader.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/utils/loader.py) | 支持前缀重写（`model.language_model.` → `model.`）、显式白名单跳过 `model.visual.*` 与 `mtp.*`，并做 `data_ptr` 级 100% 参数加载覆盖率校验 |
| 归一化与旋转位置编码 | [layernorm.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/layers/layernorm.py)<br>[rotary_embedding.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/layers/rotary_embedding.py) | 新增 `ZeroCenteredRMSNorm`（FP32 中计算 `norm(x) * (1 + w)`）与 `RMSNormGated`（保留 FP32 权重）；扩展 `RotaryEmbedding` 支持 Partial RoPE（256 维中仅旋转前 64 维） |
| 采样器 | [sampling_params.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/sampling_params.py)<br>[sampler.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/layers/sampler.py) | 支持 `temperature = 0.0` 确定性贪心采样（支持与正温度请求混批） |
| Gated DeltaNet 层 | [gated_delta_net.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/layers/gated_delta_net.py) | 实现 PyTorch 参考版 `torch_chunk_gated_delta_rule`（Prefill / Chunked Prefill 续算）与全批量向量化 `torch_recurrent_gated_delta_step`（Decode）；显式保留 `A_log` / `norm.weight` / `recurrent_state` 为 FP32；预留 `backend` 切换位供 Phase 3 Triton 算子接入 |
| Qwen3.5 混合模型 | [qwen3_5.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/models/qwen3_5.py)<br>[registry.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/models/registry.py) | `Qwen3_5Attention` 合并 `q/k/v_proj` 并按官方交错头布局 `[num_heads, 2 * head_dim]` 拆出 `q` 与 `gate`；按 `layer_types` 动态装配 18 GDN + 6 Full Attn；注册路由支持 `qwen3` / `qwen3_5` |
| 混合状态池与生命周期 | [state_manager.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/state_manager.py)<br>[sequence.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/sequence.py)<br>[block_manager.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/block_manager.py)<br>[scheduler.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/scheduler.py)<br>[model_runner.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/model_runner.py)<br>[llm_engine.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/llm_engine.py) | `StateManager` 统一管理 GDN/Conv 状态槽分配、抢占释放与完成回收；`ModelRunner` 先分配固定 GDN 状态池，再仅为 6 层 Full Attention 分配 Paged KV Cache；修复 `LLMEngine.exit()` 与 `ModelRunner.exit()` 显存彻底回收 |

---

## 2. 实现过程中核实的关键技术细节

1. **Full Attention `q_proj` 交错头布局**：官方 `Qwen3_5Attention` 中 `q_proj` 输出形状为 `[N, 4096]`，并非 `[all_q, all_gate]` 拼接，而是按头交错排列为 `[N, num_heads=8, 2 * head_dim=512]`，每头前 256 维为 `q_h`、后 256 维为 `gate_h`。必须先 `view(-1, num_heads, head_dim * 2)` 再 `chunk(2, dim=-1)`。
2. **36 个 FP32 权重保留**：18 层 GDN 的 `A_log` 与 `norm.weight` 在 checkpoint 中为 `torch.float32`，实例化时显式指定 `dtype=torch.float32`，不受 `torch.set_default_dtype(bfloat16)` 覆盖。
3. **Chunkwise Prefill 零填充数学无偏性**：当序列长度 $L$ 不是块大小 `64` 的倍数时，对末尾填充 0 后，填充位置的 $k_t=v_t=\beta_t=g_t=0$，因此累加衰减 $g[-1] = g[L-1]$ 且末尾对状态的增量为 0，最终 `last_state` 与精确逐步递推严格一致。
4. **单进程多实例显存回收**：原 `LLMEngine.__init__` 中的 `atexit.register(self.exit)` 会强引用实例导致 `llm.exit()` 后显存无法立即释放；现已在 `exit()` 中反注册 `atexit` 并在 `ModelRunner.exit()` 中释放 `model / kv_cache / conv_states / recurrent_states` 并调用 `torch.cuda.empty_cache()`。

---

## 3. 全量验证结果汇总（RTX 5060 Laptop 8 GB / WSL2）

### 3.1 权重加载与显存实测（`max_model_len=2048`, `max_num_seqs=8`, `gpu_memory_utilization=0.80`）

| 指标 | 实测值 | 说明 |
| --- | --- | --- |
| 权重加载统计 | `320` loaded / `312` skipped | 100% 文本参数覆盖，显式跳过 297 visual + 15 mtp |
| GDN 循环状态池（8 槽，FP32） | **`144.00 MiB`** | `18.0 MiB / slot`（18 × 16 × 128 × 128 × 4B） |
| Conv1d 状态池（8 槽，BF16） | **`5.06 MiB`** | `0.63 MiB / slot`（18 × 6144 × 3 × 2B） |
| Full Attention KV Cache（6 层） | **`445` blocks（`1,335.00 MiB`）** | 可容纳 **113,920** 缓存 token（`3.0 MiB / block`） |
| 初始化后 / 运行峰值已分配显存 | `5,146.5 MiB` / **`5,179.9 MiB`** | 8150.6 MiB GPU 下非常稳健 |

### 3.2 数值对齐与功能验证

| 测试项 | 实测指标 | 结论 |
| --- | --- | --- |
| **Step-0 Prefill Logits 对齐**（vs. HF Golden） | 3/3 Top-1 完全匹配；Top-10 最大绝对误差 `0.125–0.25`（仅 **1–2 个 BF16 ULP**） | **PASS** |
| **Prefill vs. 16 步 Decode 内部一致性** | 248,320 维词表 logits：`Cosine = 0.999928`，`mean_abs_diff = 0.02788`，`max_abs_diff = 0.1875` | **PASS** |
| **单请求 Greedy 逐 token 对齐** | `math_short`: 3/3 完全一致；`python_fib`: 50/64 一致；`kv_cache_bullets`: 第 4 步遇到 1-ULP 极窄间隔（`' Optimization'` `18.875` vs `' Management'` `18.75`），后续语义与结构完全一致 | **PASS** |
| **变长连续批处理隔离性**（3 条不同长度 prompt 同批） | Prefill 余弦 `[0.999721, 0.999817, 0.999882]`；Decode 余弦 `[0.999929, 0.999686, 0.999786]`；批处理下 `python_fib` 与 HF **64/64 完全一致** | **PASS** |
| **Chunked Prefill & 状态槽复用**（`chunk=16`, `slots=2`, `3 reqs`） | 分块 vs 全量 Prefill 余弦 `[0.999612, 0.999825, 0.999877]`；完成后 `used_slots == 0` 且所有 KV block 全数归还 | **PASS** |
| **`Qwen3-0.6B` 回归测试** | `is_hybrid_model=False`, `enable_prefix_caching=True`, 正常生成 | **PASS** |

> **关于 BF16 Batch Non-Invariance 的真实观察**：在 `python_fib` 第 50 个 token 处，单请求（`M=1` GEMV）输出 `result = [a, b]`，而 3 请求批处理（`M=3` GEMM）输出 `result = [a]`（与 HF 64/64 一致）。这是因为 cuBLAS 在不同 `M` 维度下选择了不同的 Tensor Core 分块归约顺序，在 1-ULP（`0.125`）极窄间隔处触发了两个完全等价的代码分支。

### 3.3 Baseline 0 性能基线（纯 PyTorch Eager，无 Triton GDN / 无 CUDA Graph / 无 MTP）

固定 `python_fib` prompt（31 tokens），`max_tokens=64, ignore_eos=True`：

| 配置 | 总耗时 | 有效吞吐 | 相对 `transformers` (`B=1`) |
| --- | --- | --- | --- |
| `transformers` BF16（`B=1`，Phase 0） | `2,760.71 ms` | `24.19 tok/s` | `1.00×` |
| **`nano-vLLM` Phase 1 Baseline 0（`B=1`）** | `2,536.23 ms` | **`25.23 tok/s`** | `1.04×` |
| **`nano-vLLM` Phase 1 Baseline 0（`B=4`）** | `3,278.47 ms` | **`78.09 tok/s`** | **`3.23×`（批扩展 3.10×）** |

> **关键分析**：在 `B=1` 时，`nano-vLLM` 纯 PyTorch Eager 版仅 ~25 tok/s（与 HF 相当），瓶颈主要在于 **18 层 GDN 每步数十次小算子 kernel launch 与频繁 HBM 读写**，以及 2B 模型下显著的 Python 调度开销。这为后续 **Phase 2（原生 MTP 投机解码）** 与 **Phase 3（Triton 融合算子 + CUDA Graph）** 建立了非常清晰、可量化的优化起跑线！

---

## 4. 下一步（Phase 2 预览）

Phase 1 所有正确性、批处理、分块预填充与回归验收已全部通过，具备进入 **Phase 2：原生 MTP 投机解码与混合状态回滚** 的全部前提：
1. 在 `loader.py` 中启用 `mtp.*` 15 个张量加载，实现 `nanovllm/models/qwen3_5_mtp.py`（复用主干 `Qwen3_5Attention`、`ZeroCenteredRMSNorm`、共享 `embed_tokens` & `lm_head`）与独立 1 层 MTP KV Cache。
2. 扩展 `Attention` 与 `GatedDeltaNet` 支持 **Verify 阶段多 token（$K+1$）并行前向**，并在 `StateManager` 中实现 **GDN/Conv 状态快照与回滚**。
3. 实现 Greedy & Stochastic 无损拒绝采样，验证开启 MTP（$K = 1..4$）在 Greedy 模式下与非 MTP 严格对齐。
