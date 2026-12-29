# nano-vLLM 适配 Qwen3.5-2B 与 AI Infra 深度学习方案

> **分支**：`Qwen3.5-2B`（基线提交 `516b9dd`）  
> **硬件环境**：NVIDIA GeForce RTX 5060 Laptop GPU（8151 MiB / 8 GB VRAM，Blackwell `sm_120`）  
> **目标模型**：`Qwen/Qwen3.5-2B`（纯文本主干 + 原生 MTP 权重，跳过视觉编码器）

---

## 1. 项目愿景与学习目标拆解

本项目以「**为极简推理引擎 `nano-vLLM` 完整适配 `Qwen3.5-2B`**」为工程主线，围绕现代 LLM 推理基础设施（AI Infra）中最核心的四大能力展开实战：

| 学习维度 | 对应 Qwen3.5-2B 特性 | 核心收获 |
| --- | --- | --- |
| **1. 推理引擎与混合架构适配** | 3:1 混合层结构（18 层 Gated DeltaNet 线性注意力 + 6 层带门控 GQA 全注意力） | 理解 Paged KV Cache 与固定大小 Recurrent State 混合管理的本质差异、Partial RoPE、Zero-Centered RMSNorm、引擎调度与生命周期 |
| **2. 投机解码（Speculative Decoding）** | 模型原生内置 `mtp.*` 权重（1 层 MTP Decoder） | 掌握 Draft-Verify 闭环、无损拒绝采样（Greedy & Stochastic）、**混合线性注意力状态回滚（State Rollback）** 这一前沿难点 |
| **3. 算子开发与算子融合（Triton / CUDA）** | Gated DeltaNet 递推/分块并行计算、Causal Conv1d、Gated RMSNorm、Partial RoPE | 动手编写并优化 Triton Kernel，直观体会 HBM 带宽瓶颈、Kernel Launch 开销、算子融合与 CUDA Graph 的实际收益 |
| **4. 性能建模与实验分析** | 接受率 $\alpha$、草稿长度 $K$、Batch Size $B$、248K 大词表 `lm_head` 带宽开销 | 建立投机解码吞吐/延迟解析模型与 Roofline 视角，设计对照实验定量刻画「接受率—速率」关系 |

> **为什么 Qwen3.5-2B 是 8 GB 显存下极佳的 AI Infra 学习靶机？**
> 1. **架构前沿且全能**：同时包含 Full Attention、Linear Attention（Gated DeltaNet）、Depthwise Causal Conv1d、Gated Norm、Partial RoPE、Native MTP，覆盖 2025–2026 主流推理引擎核心特性。
> 2. **显存友好**：跳过视觉塔后文本主干 + MTP 在 BF16 下仅约 **3.9 GB**，且仅 6 层全注意力需要 KV Cache（相比纯全注意力模型省 4× KV 显存），在 8 GB Laptop GPU 上有充足空间跑批处理、投机解码与 CUDA Graph。
> 3. **天然暴露真实性能瓶颈**：2B 模型单步计算量小但词表大（248,320），Decode 阶段极度受限于显存带宽与 Python/Kernel Launch 开销，非常适合做算子融合、CUDA Graph 与 MTP 性价比分析。

---

## 2. Qwen3.5-2B 架构剖析与 8 GB 显存预算

### 2.1 模型关键配置（待 Phase 0 用本地 `config.json` 最终核实）

`Qwen/Qwen3.5-2B` 顶层为多模态配置（`Qwen3_5ForConditionalGeneration`），纯文本推理读取 `config.text_config`（`model_type = "qwen3_5_text"`）：

| 配置项 | 典型官方值 | 对 nano-vLLM 的影响 |
| --- | --- | --- |
| `num_hidden_layers` | `24` | 18 层 `linear_attention` + 6 层 `full_attention`（按 `layer_types` 动态构建） |
| `hidden_size` / `intermediate_size` | `2048` / `6144` | 标准 SwiGLU MLP（`silu`） |
| `vocab_size` / `tie_word_embeddings` | `248320` / `true` | Embedding 与 LM Head 共享权重，仅此一项占约 **1.02 GB**（BF16） |
| Full Attention (`full_attention`) | `num_heads=8`, `num_kv_heads=2`, `head_dim=256`, `attn_output_gate=true` | `q_proj` 输出含 Q 与 Output Gate（`2 × 8 × 256`）；输出需乘 `sigmoid(gate)` |
| RoPE 配置 | `partial_rotary_factor=0.25`（仅旋转 64 维，192 维透传），`rope_theta=1e7` | 现有 `rotary_embedding.py` 强制 `rotary_dim == head_dim`，需扩展 Partial RoPE |
| Gated DeltaNet (`linear_attention`) | `num_k_heads=16`, `k_dim=128`, `num_v_heads=16`, `v_dim=128`, `conv_kernel=4` | 每条序列维护 FP32 循环状态 $S \in \mathbb{R}^{16 \times 128 \times 128}$ 与卷积缓存 $C \in \mathbb{R}^{6144 \times 3}$ |
| 归一化层 | `Qwen3_5RMSNorm`（零中心 `1 + weight`）+ `Qwen3_5RMSNormGated` | 不能直接复用现有 `RMSNorm`，否则数值彻底发散 |
| 原生 MTP 模块 | `mtp_num_hidden_layers=1`（`mtp.pre_fc_norm_*`, `mtp.fc`, `mtp.layers.0`, `mtp.norm`） | 共享主干 Embedding 与 LM Head；`mtp.layers.0` 为全注意力 Decoder 层 |

### 2.2 RTX 5060 Laptop（8 GB VRAM）精细显存预算

| 显存占用项 | 计算方式 | 预估占用 |
| --- | --- | --- |
| 文本主干权重（BF16） | Embedding(1.02 GB) + 24×MLP(1.81 GB) + 18×GDN(0.76 GB) + 6×Attn(0.18 GB) | **~3.77 GB** |
| 原生 MTP 权重（BF16） | `mtp.fc`(16 MB) + `mtp.layers.0`(105 MB)，共享 Embedding/LM Head | **~0.12 GB** |
| 视觉编码器（`model.visual.*`） | **加载时显式跳过** | **0 GB**（节省 ~0.8 GB） |
| CUDA Context / PyTorch 运行时 | 驱动与框架基础开销（Windows/WSL2） | **~0.5–0.8 GB** |
| **静态基础占用合计** | — | **~4.4–4.7 GB** |
| **剩余动态显存池** | 供 KV Cache + GDN 状态池 + 激活值 + CUDA Graph Pool | **~3.2–3.5 GB** |

动态缓存开销估算（非常宽裕）：
- **Full Attention KV Cache（6 层主干 + 1 层 MTP）**：
  - 每 token 仅占 $7 \times 2 \times (2 \times 256) \times 2\text{ B} = 14\text{ KB/token}$。
  - 每个 `block_size=256` 的物理块仅占 **3.5 MB**；分配 256 个块（支持 65,536 总缓存 token）仅耗 **0.90 GB**！
- **Gated DeltaNet 混合状态池（18 层，每条活跃序列）**：
  - 循环状态 $S$（FP32）：$18 \times 16 \times 128 \times 128 \times 4\text{ B} = \mathbf{18.0\text{ MB/seq}}$。
  - 卷积状态 `conv_state`（BF16）：$18 \times 6144 \times 3 \times 2\text{ B} = \mathbf{0.65\text{ MB/seq}}$。
  - 若预留 `max_num_seqs=32` 槽位：约 **0.60 GB**；投机解码若额外保留 1 份回滚快照（或针对 $B \le 8$ 保留 $K$ 步快照），增加 **~0.15–0.60 GB**，完全在 8 GB 预算内可控！

> **关键配置建议**：在 8 GB 显存上，首版将默认 `max_model_len=4096`、`max_num_seqs=32`、`max_num_batched_tokens=4096`、`gpu_memory_utilization=0.85`，避免 OOM。

---

## 3. 现有 nano-vLLM 代码基线差距分析

对照当前分支（`516b9dd`）代码，识别出必须改造的模块：

```mermaid
flowchart LR
    subgraph Engine["Engine 层改造"]
        CFG["config.py\n提取 text_config & 混合参数"]
        SCH["scheduler.py\n支持状态槽位分配 & MTP 步进"]
        BM["block_manager.py\nHybrid: KV Blocks + State Slots"]
        MR["model_runner.py\n模型注册、混合缓存、Draft/Verify 循环"]
        CTX["utils/context.py\n传递 state_indices & verify 元信息"]
    end

    subgraph Model["Model & Layers 层改造"]
        LDR["utils/loader.py\n跳过 visual.*、路由 mtp.*、覆盖率校验"]
        NORM["layers/layernorm.py\nZeroCenteredRMSNorm & RMSNormGated"]
        ROPE["layers/rotary_embedding.py\n支持 Partial RoPE (rotary_dim < head_dim)"]
        GDN["layers/gated_delta_net.py (新)\nGDN 递推/分块 + Conv1d"]
        M35["models/qwen3_5.py (新)\nHybrid Decoder + Gated Full Attn"]
        MTP["models/qwen3_5_mtp.py (新)\nMTP 预测头 + 共享 Embed/LMHead"]
        SMP["layers/sampler.py\n支持贪心 & 投机拒绝采样"]
    end

    CFG --> MR --> M35
    SCH --> BM --> MR
    CTX --> M35
    CTX --> GDN
    LDR --> M35
    LDR --> MTP
    M35 --> MTP --> SMP
```

| 现有文件 | 当前限制 | 改造方案 |
| --- | --- | --- |
| [config.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/config.py) | 直接读 `hf_config.max_position_embeddings` | 识别 `qwen3_5` 嵌套结构，抽离 `text_config`，新增 `enable_mtp`、`num_speculative_tokens`、`max_state_slots` 等字段 |
| [loader.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/utils/loader.py) | 假设所有 safetensors 键都在模型中且名称一致 | 支持前缀映射（`model.language_model.` → `model.`）、白名单跳过 `model.visual.*`、按开关加载 `mtp.*`、强制**权重加载覆盖率断言**（防止 MTP 未加载导致随机权重 0% 接受率！） |
| [layernorm.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/layers/layernorm.py) | 仅支持 `x * weight` | 新增 `ZeroCenteredRMSNorm`（`x * (1 + weight)`）与 `RMSNormGated`（`norm(x) * weight * silu(z)`） |
| [rotary_embedding.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/layers/rotary_embedding.py) | `assert rotary_dim == head_size` | 支持 `rotary_dim < head_size`（仅对前 `rotary_dim` 维施加旋转），并验证纯文本下与 MRoPE 等价性 |
| [attention.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/layers/attention.py) | 仅支持单 token decode 或 prefill | 扩展支持 **Verify 阶段多 token（$K+1$）并行 causal attention with KV cache**，并兼容 Blackwell `sm_120`（FlashAttention / SDPA 回退） |
| [model_runner.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/model_runner.py) | 硬编码 `Qwen3ForCausalLM` 且按全部层分配 KV Cache | 引入模型注册表；仅为 `full_attention` 层（及 MTP 层）分配 KV Cache；为 `linear_attention` 层分配 State Pool；增加 Speculative Draft-Verify 执行路径 |
| [scheduler.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/scheduler.py) & [block_manager.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/nanovllm/engine/block_manager.py) | 仅管理 KV Block，每轮 decode 固定 `+1` token | 联合管理 `StateManager` 槽位（分配/抢占释放/结束释放）；Qwen3.5 首版关闭 Prefix Caching（线性状态无法仅凭前缀块直接拼接）；支持单步提交 $1 \sim K+1$ 个已接受 token |

---

## 4. 五阶段实施路线图（Milestones）

坚持 **「正确性先行 → 闭环打通 → 算子深潜 → 科学实验」** 的工程纪律，每个阶段都有明确的验收标准，不把未验证的优化混在一起导致难以定位 Bug。

> **注**：仓库远程分支 `origin/mtp` 保留了早期在 `Qwen3.5-0.8B` 上的纯文本探索记录，可供对照参考；本分支（`Qwen3.5-2B`）从干净基线 `516b9dd` 出发，采用更清晰、为后续 MTP 与 Triton 算子预留接口的模块化设计。

### Phase 0：环境基线、权重核验与显存体检（预计 1–2 天）

- **核心任务**：
  1. 确认执行环境（WSL2 / Linux CUDA 12.8+、PyTorch 对 Blackwell `sm_120` 支持、Triton 版本、FlashAttention 或 SDPA 可用性），确保原有 `Qwen3` 回归测试可运行。
  2. 下载 `Qwen/Qwen3.5-2B` 官方权重，编写核验脚本检查：
     - `config.json` 中 `text_config` 所有精确字段与 `layer_types` 序列；
     - `model.safetensors.index.json` 中 `model.language_model.*` 与 `mtp.*` 张量键名、Shape、Dtype（**重点确认 `mtp.*` 权重真实存在且非全零/未缺失**）；
     - 使用官方 `transformers` 跑通 2–3 条固定 prompt 的 Greedy（$T=0$）参考输出与首步 logits，作为后续数值对齐的 **Golden Reference**。
- **验收标准**：
  - 产出 `docs/01_model_audit_and_vram.md`，记录固定模型 revision、完整权重统计、参考 token 序列及 `transformers` 显存/速度基线。

### Phase 1：Qwen3.5-2B 纯文本主干适配与数值对齐（预计 3–5 天）

- **核心任务**：
  1. **基础层扩展**：实现 `ZeroCenteredRMSNorm`、`RMSNormGated`、Partial RoPE（先用 PyTorch 保证精度对齐）。
  2. **Gated DeltaNet 参考实现（PyTorch Eager 版）**：
     - 严格对齐 `transformers` 数学语义：投影 `in_proj_qkv` / `in_proj_z` / `in_proj_b` / `in_proj_a` → Causal Conv1d + SiLU → L2 Norm($Q, K$) → 门控衰减 $g_t = -\exp(A_{\log}) \cdot \text{softplus}(a_t + b_{\text{dt}})$ 与更新率 $\beta_t = \sigma(b_t)$ → Delta Rule 状态更新：
       $$S_t = \exp(g_t) \cdot S_{t-1} + \beta_t \cdot k_t \otimes (v_t - \exp(g_t) S_{t-1}^\top k_t), \quad o_t = S_t^\top q_t$$
     - 输出经 `RMSNormGated(o, z)` 后过 `out_proj`。
     - 状态 $S$ 强制保留 **FP32**，避免 BF16 递推累积误差。
  3. **Gated Full Attention**：支持 `q_proj` 拆分为 `(q, gate)`、`q_norm/k_norm`（Zero-Centered）、Partial RoPE、输出乘 `sigmoid(gate)`。
  4. **混合缓存与引擎集成**：
     - 新增 `StateManager` 管理每条序列的 `state_slot`（`conv_state` + `recurrent_state`），接入 `Scheduler`（分配、抢占释放、完成释放）与 `ModelRunner`。
     - 在 `Qwen3.5` 模式下显式禁用 Prefix Caching（或打标提示），跑通单请求、变长 Batch、Chunked Prefill。
- **验收标准**：
  - 单步 Logits 与 `transformers` Golden Reference 的最大绝对误差 / Cosine Similarity 达标（BF16 下 Cosine > 0.9999，Greedy Top-1 token 在长生成中高度对齐）。
  - 连续批处理（多条不同长度 prompt 同时生成）与原有 `Qwen3` 回归测试全部通过。
  - 建立 **Baseline 0（纯 PyTorch Eager，无 MTP）** 的 Prefill / Decode tok/s 与显存基线。

### Phase 2：原生 MTP 投机解码与混合状态回滚（预计 4–6 天）

这是本项目在**推理系统设计层面最具含金量的阶段**！

#### 2.1 MTP 前向计算流
Qwen3.5 的原生 MTP 层结构如下（1 层全注意力 Decoder，共享主干 Embedding 与 LM Head）：

```mermaid
flowchart LR
    H["主干第 t 步 Hidden State h_t"] --> NH["mtp.pre_fc_norm_hidden"]
    T["已确认/草稿 Token y_{t+1}"] --> EMB["Shared embed_tokens"] --> NE["mtp.pre_fc_norm_embedding"]
    NH --> CAT["Concat (dim=-1, 4096)"]
    NE --> CAT
    CAT --> FC["mtp.fc (4096 -> 2048)"]
    FC --> L0["mtp.layers.0 (Full Attn + MLP)\n维护独立 1 层 KV Cache"]
    L0 --> N["mtp.norm"]
    N --> LM["Shared lm_head (248320)"]
    LM --> DRAFT["预测草稿 Token d_{t+2}\n& 输出下一隐藏态 h'_{t+1}"]
```

- **单步 ($K=1$) 与多步 ($K>1$) 递推草稿**：
  - 仅 1 层 MTP 权重也可以通过**自回归滚动（Auto-regressive Drafting）** 提出 $K$ 个草稿 token：第 $j$ 步将上一步 MTP 输出的隐藏态 $h^{(j-1)}$ 与草稿 token $d_j$ 再次送入 `mtp.layers.0`，连续滚动 $K$ 次得到 $(d_1, \dots, d_K)$ 及其分布 $q_1, \dots, q_K$。
  - 这样就可以在同一个 2B 模型上自由调节草稿长度 $K \in \{1, 2, 3, 4, 5\}$ 进行实验！

#### 2.2 核心难点：混合架构下的状态回滚（Hybrid State Rollback）

在纯 Transformer 模型中，Verify 阶段一次性输入 $K+1$ 个 token（$y_t, d_1, \dots, d_K$），若有 $a \in [0, K]$ 个草稿被接受，KV Cache 回滚非常简单——只需将有效长度更新为 `len + a + 1`，被拒绝槽位下次直接覆盖即可。

但在 **Qwen3.5（含 18 层 Gated DeltaNet + Conv1d）** 中，循环状态 $S$ 和卷积窗口 `conv_state` 是**原地演进（In-place Mutated）**的！若 Verify 跑完 $K+1$ 个 token 后发现第 2 个草稿被拒，状态已经推进到了第 $K+1$ 步，**不可逆**！

**本方案设计两种渐进式状态回滚策略（从简单正确到零冗余高性能）**：
1. **策略 A（Phase 2.1 首版验证用 — Pre-Verify Snapshot + Replay）**：
   - Verify 前将当前活跃序列的 `recurrent_state` 与 `conv_state` 拷贝至 `backup_state`；
   - Verify 结束后若全部接受（$a = K$），直接提交当前状态；
   - 若部分接受（$a < K$），从 `backup_state` 恢复并对前 $a+1$ 个有效 token 重放更新（或直接在 Verify 循环中缓存每步中间态）。
2. **策略 B（Phase 2.2 / Phase 3 进阶优化 — Intermediate State Cache / Spec-Verify Kernel）**：
   - 由于 $K$ 通常很小（$K \le 4$），在 Verify 步推进 $0, 1, \dots, K$ 时，在临时缓冲区保存每步结束后的状态快照 $S^{(0)}, S^{(1)}, \dots, S^{(K)}$（或仅在 Triton Kernel 内按步写回临时槽位）；
   - 拒绝采样得出每条序列的接受数 $a_i$ 后，仅用一次轻量级 Gather/Copy 将 $S^{(a_i)}$ 写回正式状态槽位——**完全消除重算（Zero Replay Overhead）**！
   - 同样需同步维护 `mtp.layers.0` 的 1 层 KV Cache（确保与主干接受位置严格对齐，尤其在部分拒绝时将新接受的 bonus token 同步喂给 MTP 或正确重置位置）。

#### 2.3 无损验证算法（Lossless Verification）
- **Greedy 模式（$T = 0$）**：逐位置比对 $\arg\max p_j == d_j$，首个不匹配处接受主模型 $\arg\max p_j$ 作为 Bonus Token；全匹配则额外接受第 $K+1$ 个位置的 Bonus Token（单步产出 $1 \sim K+1$ 个 token）。
- **Stochastic 模式（$T > 0$）**：实现经典无损拒绝采样（Leviathan et al. 2023）：
  - 以概率 $\min\left(1, \frac{p_j(d_j)}{q_j(d_j)}\right)$ 接受草稿 $d_j$；
  - 若拒绝，则从残差分布 $\text{norm}(\max(0, p_j - q_j))$ 重采样；
  - 数学保证输出分布与无投机解码的主模型**严格同分布**。

- **验收标准**：
  - **严格无损性验证**：Greedy 模式下，开启 MTP（$K=1, 2, 3, 4$）生成的完整 token 序列与 Phase 1 非 MTP 输出 **100% Bit-for-Bit / Token-for-Token 一致**！
  - Stochastic 模式下，通过卡方/分布一致性检验，确认无状态错位或回滚泄漏。
  - 支持 $B \ge 1$ 变长批量投机解码（每条序列在同一步可接受不同数量的 token！）。

---

### Phase 3：自定义 Triton 算子与算子融合（预计 5–8 天）

本阶段通过 **Profiler 驱动优化（Profile-Guided Optimization）**：先用 PyTorch Profiler / CUDA Events / Nsight Systems 对 Phase 1 & Phase 2 做耗时拆解，再按收益从高到低逐个手写 Triton Kernel 并做数值单测与加速比对比。

| 优先级 | 算子 / 融合目标 | 解决的痛点 | 学习到的核心 Kernel 技巧 |
| --- | --- | --- | --- |
| **P0** | **`fused_recurrent_gdn_decode`（Triton）** | Phase 1 PyTorch 版每层 GDN Decode 要发 10+ 个小 kernel，反复读写 $S$（18 MB/seq）与中间张量，HBM 带宽浪费严重 | 单 Kernel 融合 `g`/`beta` 计算 + Q/K L2 Norm + $S$ 衰减/更新 + 输出 $S^\top q$；片上 SRAM（Register/Shared Memory）驻留分块 $S$，HBM 读写降为 1 次 |
| **P0** | **`fused_causal_conv1d_update`（Triton）** | Decode 每步对 6144 通道做 kernel=4 卷积 + state 移位 + SiLU，PyTorch 切片拼接产生大量小拷贝 | 寄存器内完成滑窗移位、4 点乘加与 SiLU 融合，支持预留回滚快照 |
| **P1** | **`chunk_gated_delta_rule`（Triton Prefill）** | 长 Prompt Prefill 若用串行递推无法吃满 Tensor Core，耗时随序列长度线性变慢 | 掌握线性注意力最经典的 **Chunkwise Parallel（WY 表示 + `tl.dot` 分块矩阵乘）** 算法，理解块内并行与块间状态传递 |
| **P1** | **`fused_spec_verify_gdn`（Triton）** | 投机解码 Verify 一次处理 $K+1$ 个 token 且需保存中间态以支持零重算回滚 | 扩展 P0 递推 Kernel 支持小步长 $L=K+1$ 连续演进，一次加载 $S$ 到 SRAM 连续跑完 $K+1$ 步，顺带写出中间态或按 `accepted_idx` 直接提交 |
| **P2** | **`fused_rmsnorm_zero_centered` & `fused_rmsnorm_gated`（Triton）** | Zero-Centered Residual-Add + RMSNorm 以及 GDN 尾部 RMSNorm + SiLU Gate 均为典型 Memory-Bound 逐元素算子 | Warp/Block Reduction、Welford/Two-Pass 数值稳定（FP32 累加）、Residual Fusion |
| **P2** | **`fused_partial_rope`（Triton）** | `head_dim=256` 中仅 64 维做旋转，PyTorch `torch.cat` 额外搬运了 192 维未旋转数据 | 原地（In-place）仅对前 64 维读写旋转，跳过后 192 维，进一步可尝试与 `q_norm / k_norm` 融合 |
| **P3** | **CUDA Graph 捕获（Decode & MTP Step）** | 2B 模型单步 GPU 计算仅几毫秒，Python 调度与 Kernel Launch 延迟占比极高 | 静态缓冲设计、Padding Batch Size 分桶、将 GDN + Full Attn + MTP 整条 Decode 路径纳入 CUDA Graph |

> **可选对照**：在完成自己手写的 Triton Kernel 后，可引入 `flash-linear-attention`（FLA）的工业级 Kernel 作为天花板对照（Reference Ceiling），对比自己实现的带宽利用率（GB/s）与 FLA 差距，这是极佳的进阶校准方式。

---

### Phase 4：接受率与生成速率关系实验体系（预计 3–4 天）

本阶段围绕「**投机解码接受率 $\alpha$ 如何定量决定生成速率，以及在 2B 大词表模型上的边界条件**」开展系统化实验。

#### 4.1 理论建模（先推导，再实测验证）

设草稿长度为 $K$，第 $i$ 步草稿的条件接受率为 $\alpha_i$（若近似独立同分布则 $\alpha_i = \alpha$），单轮 Verify 期望产出的有效 token 数为：
$$\mathbb{E}[\tau(K, \alpha)] = 1 + \sum_{i=1}^{K} \prod_{j=1}^{i} \alpha_j \approx \frac{1 - \alpha^{K+1}}{1 - \alpha}$$

设批量大小为 $B$，主模型单步前向耗时 $T_{\text{target}}(1, B)$，Verify $K+1$ 个 token 耗时 $T_{\text{target}}(K+1, B)$，MTP 单步草稿耗时 $T_{\text{draft}}(1, B)$，状态快照/回滚与采样等额外开销为 $T_{\text{ovh}}(K, B)$，则理论端到端加速比为：
$$\text{Speedup}(K, B, \alpha) = \frac{\mathbb{E}[\tau(K, \alpha)] \cdot T_{\text{target}}(1, B)}{K \cdot T_{\text{draft}}(1, B) + T_{\text{target}}(K+1, B) + T_{\text{ovh}}(K, B)}$$

> **Qwen3.5-2B 专属的深度 Infra 洞察（LM Head 带宽陷阱）**：
> 在常规大参数模型（如 70B）中，1 层 MTP 的权重占比仅约 1%–2%。但在 **Qwen3.5-2B** 中，因为词表高达 **248,320**，共享 `lm_head` 权重独占 **1.02 GB**（超过整个文本主干 3.77 GB 的 **27%**！）。
> 这意味着每多滚 1 步 MTP 草稿，除了读 0.12 GB 的 MTP Decoder 权重外，还必须再读一遍 **1.02 GB 的 LM Head 权重**！在 Memory-Bound 的 $B=1$ 场景下，$T_{\text{draft}}(1, 1)$ 很可能高达 $T_{\text{target}}(1, 1)$ 的 **25%–35%**！
> 这将导致：
> 1. 存在一个非常敏锐的**盈亏平衡接受率 $\alpha_{\text{break-even}}$** 和 **最优草稿步数 $K^*(B, \alpha)$**（未必 $K$ 越大越好）；
> 2. **Verify 阶段只对最后需要验证的 $K+1$ 个位置算 LM Head，而 Draft 每步都要算一遍 LM Head**——这一现象用实验量化出来，会是非常硬核的 AI Infra 结论！

#### 4.2 四组核心实验设计

1. **实验一：真实场景多域评测（Natural $\alpha$ & Speedup）**
   - **任务集**：代码补全（Python/C++，预期高 $\alpha$）、JSON/结构化抽取（极高 $\alpha$）、数学推理（中等 $\alpha$）、开放式对话/写作（较低 $\alpha$）。
   - **变量**：$K \in \{0\text{ (Baseline)}, 1, 2, 3, 4, 5\}$，Temperature $T \in \{0.0, 0.3, 0.6, 1.0\}$。
   - **指标**：每位置接受率 $(\alpha_1, \dots, \alpha_K)$、平均每步产出 token 数 $\bar{\tau}$、Decode 吞吐（tok/s）、TPOT（ms/token）、相对加速比。

2. **实验二：可控接受率扫描（Controlled $\alpha \in [0, 1]$ vs. Speed 曲线）**
   - **方法**：在验证器中构造一个可控实验开关（Synthetic Acceptance Harness），在真实执行完整 Draft + Verify + Rollback 计算的前提下，以目标概率 $\alpha \in \{0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$ 精确控制接受长度（同时记录真实回滚开销）。
   - **产出**：绘制「**接受率 $\alpha$ — 实际生成速率（tok/s）与加速比**」曲线族（不同 $K$、不同 $B$），并将第 4.1 节的理论预测曲线叠加对比，找出实测与理论的残差来源（例如状态回滚开销、CPU 调度抖动）。

3. **实验三：Batch Size 扩展与 Roofline 拐点实验（Memory-Bound → Compute-Bound）**
   - **变量**：$B \in \{1, 2, 4, 8, 16, 32\}$，固定高/中/低三种 $\alpha$ 场景，对比 $K=0$ 与最优 $K$。
   - **目的**：观察随着 $B$ 增大、算术强度（Arithmetic Intensity）上升后，Verify $K+1$ 个 token 的耗时 $T_{\text{target}}(K+1, B)$ 何时开始线性增长，从而找到 RTX 5060 Laptop 上投机解码从「加速」转为「负优化」的临界 Batch Size $B_{\text{crit}}$。

4. **实验四：全栈优化瀑布图（Optimization Waterfall & Profiling Breakdown）**
   - 使用统一测试集，逐层叠加并记录每一步优化的端到端收益与算子占比分解：
     - `v0`: PyTorch Eager Baseline（无 MTP）
     - `v1`: + Triton Fused GDN Decode & Causal Conv1d
     - `v2`: + Triton Chunkwise GDN Prefill
     - `v3`: + Triton Fused Zero-Centered RMSNorm / GatedNorm / Partial RoPE
     - `v4`: + CUDA Graph
     - `v5`: + Native MTP Speculative Decoding（最优 $K^*$ + 零重算状态回滚）
   - 同步输出每步耗时分解图：**GDN vs. Full Attn vs. MLP vs. Backbone LM Head vs. MTP Decoder vs. MTP LM Head vs. Rollback & Sampling vs. Host Overhead**。

---

## 5. 关键工程风险与应对预案

| 风险点 | 具体表现 | 预防与应对方案 |
| --- | --- | --- |
| **Blackwell `sm_120` 算子生态兼容** | `flash-attn` 在 RTX 5060 Laptop 上可能编译困难或尚无预编译 wheel | Phase 0 先验证 `flash-attn`；若受阻，先用 PyTorch 2.7+ 原生 `scaled_dot_product_attention`（支持 Blackwell Flash/CuDNN 后端）或手写 Triton PagedAttention 兜底，不卡主线 |
| **Windows 与 WSL2 环境差异** | `nccl` 与标准 `triton` 面向 Linux CUDA | 代码在 Windows 仓库维护，运行、Profiling 与 Triton 编译统一在 **WSL2 (Ubuntu + CUDA 12.8+)** 下执行（或确认本地 `triton-windows` + `gloo` 单卡模式，单卡 TP=1 甚至可移除对 NCCL 的强依赖） |
| **MTP 权重缺失或映射错误** | 若加载漏掉 `mtp.*`，MTP 层为随机权重，接受率跌至 0% | 在 `loader.py` 实现严格的权重覆盖率审计（未匹配键、未加载参数直接报错），Phase 2 前先对 MTP 单独测 Top-1 预测准确率 |
| **GDN 数值漂移** | 循环状态若用 BF16 存储，长文本生成会出现乱码或与 HF 不一致 | 循环状态 $S$ 严格保留 **FP32**；每个子模块（Conv1d、GDN、Gated Attn、MTP）均编写独立单元测试与 `transformers` 逐层比对 |
| **8 GB 显存 OOM** | CUDA Graph 捕获多档 `graph_bs` 或 Verify 缓冲区过大导致显存溢出 | 精简 `graph_bs = [1, 2, 4, 8, 16]`；关闭视觉权重加载；预分配固定上限的 State Pool 与 Snapshot Buffer |

---

## 6. 建议代码目录规划

保持 `nano-vLLM` 简洁优雅的风格，新增文件清晰解耦：

```text
nano-vLLM-Learning/
├── docs/
│   ├── README.md                              # 文档总索引
│   ├── qwen3_5_2b_adaptation_plan.md          # 本方案文档
│   └── ...                                    # 各阶段实验与技术总结
├── nanovllm/
│   ├── engine/
│   │   ├── state_manager.py                   # [新增] GDN/Conv 状态槽位与投机回滚快照管理
│   │   ├── spec_decoder.py                    # [新增] MTP Draft-Verify 调度与无损拒绝采样
│   │   └── ...                                # 改造 config / scheduler / model_runner
│   ├── layers/
│   │   ├── gated_delta_net.py                 # [新增] Gated DeltaNet 层（PyTorch 参考 + Triton 切换）
│   │   ├── kernels/                           # [新增] 自研 Triton 算子集合
│   │   │   ├── gdn_recurrent.py               #   - Fused GDN Decode & Spec-Verify Kernel
│   │   │   ├── gdn_chunk.py                   #   - Chunkwise Parallel GDN Prefill Kernel
│   │   │   ├── causal_conv1d.py               #   - Fused Causal Conv1d + SiLU + State Update
│   │   │   └── fused_norm_rope.py             #   - ZeroCenteredRMSNorm / RMSNormGated / Partial RoPE
│   │   └── ...                                # 扩展 layernorm / rotary_embedding / attention / sampler
│   └── models/
│       ├── registry.py                        # [新增] 按 model_type 动态路由模型与 MTP
│       ├── qwen3.py                           # [保留] 回归基线
│       ├── qwen3_5.py                         # [新增] Qwen3.5 混合主干模型
│       └── qwen3_5_mtp.py                     # [新增] Qwen3.5 原生 MTP 预测头
├── scripts/
│   ├── audit_qwen3_5_2b.py                    # [新增] Phase 0 权重/配置核验与 Golden Reference 生成
│   ├── bench_kernels.py                       # [新增] Phase 3 单算子带宽与延迟基准测试
│   └── exp_mtp_alpha_speed.py                 # [新增] Phase 4 接受率—速率对照与 Roofline 实验
└── tests/
    ├── test_qwen3_regression.py               # [新增] Qwen3 原路径回归测试
    ├── test_qwen3_5_layers.py                 # [新增] 逐层数值对齐 & Triton vs PyTorch 精度单测
    └── test_mtp_equivalence.py                # [新增] MTP 投机解码无损等价性与回滚测试
```

---

## 7. 推荐立即启动的下一步（Phase 0 Checklist）

1. 确认你的运行环境（WSL2 还是原生 Windows？PyTorch / CUDA / Triton / `transformers` 版本）以及 `Qwen/Qwen3.5-2B` 本地存放路径。
2. 编写并运行 `scripts/audit_qwen3_5_2b.py`，核实 `config.json`、`mtp.*` 权重清单，并导出 3 条 prompt 的 `transformers` Golden Reference。
3. 核验通过后，正式进入 Phase 1 实现 Qwen3.5-2B 纯文本主干推理。
