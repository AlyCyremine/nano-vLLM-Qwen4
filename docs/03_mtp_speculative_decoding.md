# Phase 2：Qwen3.5-2B 原生 MTP 投机解码与混合状态回滚报告

> **完成日期**：2026-12-08  
> **分支**：`Qwen3.5-2B`  
> **探针脚本**：[probe_qwen3_5_mtp.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/scripts/probe_qwen3_5_mtp.py)  
> **验证套件**：[test_mtp_phase2.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/tests/test_mtp_phase2.py)  
> **实测数据**：[qwen3_5_2b_phase2_results.json](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/tests/fixtures/qwen3_5_2b_phase2_results.json)

---

## 1. 原生 MTP 前向语义的实证锁定

在接入引擎前，先通过 [probe_qwen3_5_mtp.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/scripts/probe_qwen3_5_mtp.py) 在真实 `Qwen/Qwen3.5-2B` 权重（`335` 张量全覆盖：`320` 语言主干 + `15` MTP，跳过 `297` 视觉张量）上验证了 3 个核心语义细节：

1. **拼接顺序**：与 vLLM `qwen3_5_mtp.py` 一致：
   $$x_{\text{mtp}} = W_{\text{fc}} \cdot \operatorname{Concat}\Big(\text{ZeroCenteredRMSNorm}_{\text{emb}}(E(y_{t+1})),\; \text{ZeroCenteredRMSNorm}_{\text{hid}}(h_t)\Big)$$
2. **主干隐藏态入口（实测对比）**：

| 隐藏态输入口 | `python_fib` Top-1 准确率 | `kv_cache_bullets` Top-1 准确率 | 结论 |
| --- | --- | --- | --- |
| **post-`model.norm`**（最终归一化后） | **`96.83%`（61/63）** | **`63.49%`（40/63）** | **官方语义** |
| pre-`model.norm`（残差相加后、未归一化） | `87.30%`（55/63） | `57.14%`（36/63） | 偏低 ~6–9% |

3. **位置编码与共享 KV 页表**：RoPE 严格依赖相对位置差，`pos_offset = 0` 与 `pos_offset = 1` 结果完全等价。采用 `pos_offset = 0` 后，MTP 的 1 层 Full Attention 与主干的 6 层 Full Attention 可以**共享同一张 `seq.block_table`**，直接复用统一的 7 层 Paged KV Cache（`[2, 7, num_blocks, 256, 2, 256]`），无需维护第二套 `BlockManager`。

---

## 2. 核心架构与混合状态回滚机制（Zero-Replay Rollback）

### 2.1 四步投机闭环（每轮 Decode）

```mermaid
flowchart TD
    S1["Step 1: MTP Sync + Draft #1\n把上轮已确认的 (tokens, exact target_hiddens) 批量同步进 MTP KV Cache\n→ mtp_cached_tokens == num_cached_tokens，同时产出 d_1"]
    S2["Step 2: MTP Autoregressive Rollout (K > 1)\n将 (d_j, h_mtp_j) 滚动送入 mtp.layers.0 共 K-1 次\n→ 得到草稿序列 [d_1, ..., d_K] 与分布 q_1..q_K（仅随机采样时算）"]
    S3["Step 3: Target Multi-Token Verify (L = K + 1)\n主干一次性前向 [y_last, d_1, ..., d_K]：\n• 6 层 Full Attn：复用 flash_attn_varlen_func + block_table\n• 18 层 GDN：不覆写主状态池，逐步写入 verify_*_states[slot, 0..K]"]
    S4["Step 4: 无损拒绝采样 + 零重算提交\n算出每条序列接受长度 a_i ∈ [0, K]，产出 a_i + 1 个 token：\n• 2 行向量化提交 GDN/Conv：states[:, slots] = verify_states[:, slots, a]\n• 暂存 [d_1..d_a, bonus] 与 exact target_hiddens[:a+1] 供下轮 Step 1 同步"]

    S1 --> S2 --> S3 --> S4 --> S1
```

### 2.2 为什么这套设计能做到“零重算、异构批、MTP 零漂移”？

1. **18 层 GDN + Conv1d 零重算回滚（Zero-Replay State Commit）**：
   - 在 [gated_delta_net.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/layers/gated_delta_net.py) 中，`_forward_verify` 克隆初始 `conv_state` / `recurrent_state` 后推进 $K+1$ 步，把每步结束态写入预分配的 `verify_conv_states[:, slots, t]` 与 `verify_recurrent_states[:, slots, t]`；
   - 拒绝采样得到批内每条请求各自不同的接受数 `acc_long`（例如 `[3, 0, 2]`）后，[model_runner.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/model_runner.py) 只需**两行全层向量化索引赋值**：
     ```python
     self.conv_states[:, slots_long] = self.verify_conv_states[:, slots_long, acc_long]
     self.recurrent_states[:, slots_long] = self.verify_recurrent_states[:, slots_long, acc_long]
     ```
   - 相比“预快照 + 被拒后重放”，彻底消除了重算延迟，并天然支持同一 Batch 内不同请求接受不同长度。
2. **MTP KV Cache 严格同步（零漂移）**：
   - Rollout 期间写入的临时 MTP KV 槽位不会推进 `seq.mtp_cached_tokens`；下一轮 Step 1 直接用主干 Verify 返回的**精确 Target 隐藏态** `target_hiddens[i, :a+1]` 覆盖写入，确保 MTP KV Cache 永远与主干完全对齐，不会被草稿误差或被拒 token 污染。
3. **Chunked Prefill 无缝兼容**：
   - 若长 Prompt 被拆成多段 Prefill，中间段结束后立即调用 `_run_mtp_sync` 将已知的下一 token 与主干隐藏态刷入 MTP KV Cache，既支持任意分块长度又避免在显存中堆积整段 Prompt 的隐藏态。

### 2.3 新增 / 改造文件清单

| 文件 | 改动说明 |
| --- | --- |
| [qwen3_5_mtp.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/models/qwen3_5_mtp.py)（新增） | 实现 `Qwen3_5MTP` 与 `Qwen3_5MTPDecoderLayer`（复用 `Qwen3_5Attention`、`Qwen3_5MLP`、`ZeroCenteredRMSNorm`，共享主干 Embedding 与 LM Head） |
| [spec_decoder.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/spec_decoder.py)（新增） | 实现无损验证器 `verify_draft_tokens`（Greedy + Leviathan et al. 2023 Stochastic 拒绝采样）、`sample_with_probs` 与 `SpecStats`（统计总接受率、$\bar{\tau}$ 及逐位置条件接受率 $\alpha_1, \dots, \alpha_K$） |
| [gated_delta_net.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/layers/gated_delta_net.py) | 新增 `_forward_verify` 批量多步递推与中间态记录 |
| [model_runner.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/model_runner.py) | 分配 Verify 中间态池与 7 层 KV Cache；实现 `_run_prefill_with_mtp`、`_run_mtp_sync`、`_run_speculative_decode` |
| [scheduler.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/scheduler.py) & [block_manager.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/block_manager.py) | 新增 `can_append_n` / `may_append_n` 预留 $K$ 个草稿槽块；支持每轮提交 $1 \sim K+1$ 个 token，精准处理 EOS、`max_tokens` 与抢占清理 |
| [config.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/config.py)、[sequence.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/sequence.py)、[context.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/utils/context.py)、[embed_head.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/layers/embed_head.py)、[llm_engine.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/llm_engine.py) | 接入 `enable_mtp` / `num_speculative_tokens` 配置、全位置 logits 开关及 `get_spec_stats()` 统计出口 |

---

## 3. 全量验证结果（RTX 5060 Laptop 8 GB / WSL2）

### 3.1 正确性与无损性验证

| 测试项 | 实测指标 | 结论 |
| --- | --- | --- |
| **Stochastic 拒绝采样单测**（2,000 次蒙特卡洛） | TV 距离 `0.0266`；理论接受率 `0.614` vs 实测 `0.586` | **PASS** |
| **强制垃圾草稿拒绝 + 18 层 GDN 回滚直检** | `accepted = 0`；回滚后 `recurrent_state` 余弦 **`0.9999979`**（max diff `0.0128`）、`conv_state` 余弦 **`0.9999906`**（max diff `0.125` = 1 BF16 ULP）、Step-0 Logits 余弦 `0.999826` | **PASS** |
| **Greedy 无损等价性（$K=1,2,3,4$ vs. $K=0$）** | `math_short` 全档位 100% 一致；**`python_fib` 在 $K=1,2,3,4$ 全部 64/64 逐 token 完全一致** | **PASS** |
| **异构多请求连续批处理**（`K=2, B=3`） | 短请求提前结束、长请求异构接受继续推进；总吞吐 `52.13 tok/s`，$\bar{\tau} = 2.26$；结束后零槽位/零 KV 块泄漏 | **PASS** |
| **端到端随机采样 MTP**（`T=0.6, K=2, B=2`） | 输出连贯有效 Python 代码，总接受率 `0.70`，$\bar{\tau} = 2.40$，零泄漏 | **PASS** |
| **Chunked Prefill + MTP + 状态槽复用**（`chunk=16, slots=2, 3 reqs`） | $\bar{\tau} = 2.24$，全部完成且零泄漏 | **PASS** |

### 3.2 草稿长度 $K \in \{0, 1, 2, 3, 4\}$ 实测速率、接受率与显存（`B = 1`，Greedy，PyTorch Eager）

#### 高接受率场景：`python_fib`（代码生成，64 tokens）

| $K$ | 逐 token 一致 | 逐位置条件接受率 $[\alpha_1, \dots, \alpha_K]$ | 总接受率 | $\bar{\tau}$（tok/step） | 耗时（ms） | 速率（tok/s） | 相对 $K=0$ 加速比 | 峰值显存（MiB） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0`（Baseline） | — | — | — | `1.00` | `2,274.3` | `28.14` | `1.00×` | — |
| `1` | **64/64** | `[0.969]` | `0.969` | `1.97` | `1,735.7` | `36.87` | **`1.31×`** | `4,150.0` |
| `2` | **64/64** | `[0.957, 0.818]` | `0.870` | `2.74` | `1,662.5` | `38.50` | **`1.37×`** | `4,298.6` |
| **`3`（当前最优）** | **64/64** | `[1.000, 0.941, 0.813]` | `0.902` | **`3.71`** | **`1,407.8`** | **`45.46`** | **`1.62×`** | `4,370.5` |
| `4` | **64/64** | `[1.000, 0.813, 0.846, 0.636]` | `0.734` | `3.94` | `1,679.6` | `38.10` | `1.35×` | `4,445.5` |

#### 中等接受率场景：`kv_cache_bullets`（英文说明文，64 tokens）

| $K$ | 逐位置条件接受率 $[\alpha_1, \dots, \alpha_K]$ | 总接受率 | $\bar{\tau}$（tok/step） | 耗时（ms） | 速率（tok/s） | 相对 $K=0$ 加速比 |
| --- | --- | --- | --- | --- | --- | --- |
| `0`（Baseline） | — | — | `1.00` | `2,258.4` | `28.34` | `1.00×` |
| **`1`（当前最优）** | `[0.575]` | `0.575` | `1.58` | **`2,161.9`** | **`29.60`** | **`1.04×`** |
| `2` | `[0.625, 0.550]` | `0.484` | `1.97` | `2,270.0` | `28.19` | `0.99×`（盈亏平衡） |
| `3` | `[0.581, 0.556, 0.400]` | `0.344` | `2.03` | `2,707.1` | `23.64` | `0.83×`（负加速） |
| `4` | `[0.567, 0.529, 0.444, 0.750]` | `0.275` | `2.10` | `2,908.0` | `22.01` | `0.78×` |

---

## 4. Phase 2 暴露的关键性能洞察（直指 Phase 3 算子融合！）

上面的数据已经非常直观地印证了我们在总方案中提出的两个核心 AI Infra 判断：

1. **为什么 `python_fib` 在 `K=3 → K=4` 时加速比反而从 `1.62×` 掉回 `1.35×`？**
   - 一方面，第 4 步边际条件接受率跌到 `0.636`，$\bar{\tau}$ 仅从 `3.71` 微增至 `3.94`（+6.2%）；
   - 另一方面，在当前 PyTorch Eager 实现中，**18 层 `GatedDeltaNet._forward_verify` 内部存在 `for t in range(K + 1)` 的 Python 循环**，每加 1 步草稿就会多发 `18 × 10+` 个小算子 Kernel Launch + 反复读写 $S$（18 MiB）与 `conv_state`，再加上每滚 1 步 MTP 都要再读一遍 **970 MiB 的 `lm_head`**！因此多出的延迟（+27%）远超 +6.2% 的 token 收益。
2. **Phase 3 自定义 Triton 算子的高价值靶点已经非常清晰**：
   - 将 **Decode 单步 GDN + Conv1d** 与 **Verify 多步 GDN + 中间态写回** 分别融合进单次 Triton Kernel（将 18 层数百次 Kernel Launch + 多次 HBM 往返压缩到极致）；
   - 将 **Prefill 分块 GDN（WY 表示）**、**ZeroCenteredRMSNorm / RMSNormGated / Partial RoPE** 融合进 Triton，并进一步捕获 **CUDA Graph** 消除 Python 调度开销；
   - 优化完成后，Phase 4 再系统化开展「接受率 $\alpha$ — 速率」理论建模与受控扫描实验，对比优化前后的盈亏平衡点与最优 $K^*$！
