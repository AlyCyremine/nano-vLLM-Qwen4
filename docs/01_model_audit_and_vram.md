# Phase 0：Qwen3.5-2B 环境基线、权重审计与显存体检报告

> **完成日期**：2026-12-02  
> **分支**：`Qwen3.5-2B`（基线提交 `516b9dd`）  
> **模型来源**：`Qwen/Qwen3.5-2B`（固定 snapshot revision：`15852e8c16360a2fea060d615a32b45270f8a8fc`）  
> **本地路径**：`.cache/Qwen3.5-2B/`（已被 `.gitignore` 忽略）  
> **Golden Reference 数据**：[qwen3_5_2b_greedy_baseline.json](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/tests/fixtures/qwen3_5_2b_greedy_baseline.json)

---

## 1. 运行环境与依赖核验

执行环境为 Windows 工作区映射至 **WSL2 Ubuntu-24.04**（`/mnt/c/ElyAkasia/Project/nano-vLLM-Learning`），使用 Conda 环境 `~/miniconda3/envs/nano-vLLM/bin/python`：

| 项目 | 实测版本 / 值 | 备注 |
| --- | --- | --- |
| OS / Kernel | `Linux-6.18.33.2-microsoft-standard-WSL2-x86_64` | WSL2 Ubuntu-24.04 |
| GPU | `NVIDIA GeForce RTX 5060 Laptop GPU` | 26 SMs，Compute Capability **`12.0`**（Blackwell `sm_120`） |
| 显存（总计 / 初始可用） | `8150.6 MiB` / `7033.0 MiB` | 原生支持 BF16 |
| Python | `3.11.15` | Conda `nano-vLLM` |
| PyTorch / CUDA Runtime | `2.11.0+cu128` / `12.8` | `torch.cuda.is_available() == True` |
| Transformers | `5.16.0` | 原生内置 `Qwen3_5Config` 与 `AutoModelForImageTextToText` |
| Triton | `3.6.0` | 就绪，可直接用于 Phase 3 自定义算子 |
| FlashAttention | `2.8.3.post1` | 已编译可用 |
| safetensors / huggingface_hub | `0.8.0` / `1.28.0` | 下载时需设 `HF_HUB_DISABLE_XET=1` 避免 XET 停滞 |
| 回归基线模型 | `~/huggingface/Qwen3-0.6B`（存在） | 可用于原有 Qwen3 路径回归验证 |

---

## 2. `config.json` 官方参数核实

顶层架构为 `Qwen3_5ForConditionalGeneration`（`model_type = "qwen3_5"`），文本主干位于 `text_config`（`model_type = "qwen3_5_text"`）：

| 配置项 | 官方实测值 | Phase 1 / 2 适配要点 |
| --- | --- | --- |
| `num_hidden_layers` | `24` | 18 层 `linear_attention` + 6 层 `full_attention`（索引 3, 7, 11, 15, 19, 23） |
| `hidden_size` / `intermediate_size` | `2048` / `6144` | `hidden_act = "silu"`，无 bias |
| `vocab_size` / `tie_word_embeddings` | `248320` / `true` | `embed_tokens` 与 `lm_head` 共享（单张量占 **970.0 MiB**） |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | `8` / `2` / `256` | `attn_output_gate = true`，`attention_bias = false` |
| `linear_num_key_heads` / `linear_key_head_dim` | `16` / `128` | `K` 总宽 2048 |
| `linear_num_value_heads` / `linear_value_head_dim` | `16` / `128` | `V` 总宽 2048；`in_proj_qkv` 输出 `6144`（`Q+K+V`） |
| `linear_conv_kernel_dim` | `4` | Depthwise Conv1d 权重 `[6144, 1, 4]` |
| `mamba_ssm_dtype` | `"float32"` | GDN 循环状态 $S \in \mathbb{R}^{16 \times 128 \times 128}$ 必须为 FP32 |
| `rms_norm_eps` | `1e-06` | `Qwen3_5RMSNorm` 采用零中心 `1.0 + weight` |
| `rope_parameters` | `rope_theta = 10000000`, `partial_rotary_factor = 0.25`, `mrope_interleaved = true`, `mrope_section = [11, 11, 10]` | Full Attention 仅对前 `64` 维施用 RoPE，后 `192` 维透传 |
| `max_position_embeddings` | `262144` | 8 GB 显存下首版默认限制 `max_model_len = 4096` |
| `mtp_num_hidden_layers` / `mtp_use_dedicated_embeddings` | `1` / `false` | 共享主干 Embedding 与 LM Head |
| `text_config.eos_token_id` / `tokenizer.eos_token_id` | `248044` (`<\|endoftext\|>`) / `248046` (`<\|im_end\|>`) | **重要差异**：见第 5 节避坑记录 |

---

## 3. Safetensors 权重清单与 MTP 非零核验

单分片文件 `model.safetensors-00001-of-00001.safetensors`（磁盘大小 `4,337.52 MiB`，共 **632 个张量**）：

### 3.1 分类汇总

| 模块分类 | 张量数 | 参数量 | 显存占用（原 dtype） | dtype 分布 | nano-vLLM 加载策略 |
| --- | --- | --- | --- | --- | --- |
| `language_model` (`model.language_model.*`) | **320** | `1,881.83 M` | **3,589.30 MiB (3.51 GiB)** | `284 BF16` + **`36 FP32`** | 必须全量加载，映射去掉 `language_model.` 前缀 |
| `visual` (`model.visual.*`) | **297** | `331.42 M` | **632.13 MiB (0.62 GiB)** | `297 BF16` | **纯文本推理显式跳过**（立省 632 MiB） |
| `mtp` (`mtp.*`) | **15** | `60.83 M` | **116.02 MiB (0.11 GiB)** | `15 BF16` | Phase 1 显式跳过；Phase 2 按 `enable_mtp` 全量加载 |
| `other` | **0** | `0` | `0` | — | 无未知孤立权重 |
| **合计** | **632** | `2,274.07 M` | **4,337.45 MiB (4.24 GiB)** | — | 覆盖率 100% |

### 3.2 原生 MTP 15 个张量逐一核验（确认 100% 为真实训练权重，无全零/缺失）

| 张量名 | Shape | Dtype | `abs_max` | `mean` | `std` | `all_zero` |
| --- | --- | --- | --- | --- | --- | --- |
| `mtp.pre_fc_norm_embedding.weight` | `[2048]` | `bf16` | `0.6406` | `-0.4304` | `0.0906` | `False` |
| `mtp.pre_fc_norm_hidden.weight` | `[2048]` | `bf16` | `0.6992` | `-0.2815` | `0.1037` | `False` |
| `mtp.fc.weight` | `[2048, 4096]` | `bf16` | `0.3125` | `5.3e-5` | `0.0064` | `False` |
| `mtp.layers.0.input_layernorm.weight` | `[2048]` | `bf16` | `1.1328` | `0.3319` | `0.1145` | `False` |
| `mtp.layers.0.self_attn.q_proj.weight` | `[4096, 2048]` | `bf16` | `0.3203` | `1.2e-5` | `0.0155` | `False` |
| `mtp.layers.0.self_attn.k_proj.weight` | `[512, 2048]` | `bf16` | `0.1670` | `1.5e-5` | `0.0118` | `False` |
| `mtp.layers.0.self_attn.v_proj.weight` | `[512, 2048]` | `bf16` | `0.3086` | `3.6e-6` | `0.0262` | `False` |
| `mtp.layers.0.self_attn.o_proj.weight` | `[2048, 2048]` | `bf16` | `0.5234` | `2.5e-6` | `0.0151` | `False` |
| `mtp.layers.0.self_attn.q_norm.weight` | `[256]` | `bf16` | `2.4375` | `0.8073` | `0.3394` | `False` |
| `mtp.layers.0.self_attn.k_norm.weight` | `[256]` | `bf16` | `2.0469` | `0.7713` | `0.3448` | `False` |
| `mtp.layers.0.post_attention_layernorm.weight` | `[2048]` | `bf16` | `0.7812` | `0.4102` | `0.1032` | `False` |
| `mtp.layers.0.mlp.gate_proj.weight` | `[6144, 2048]` | `bf16` | `0.2305` | `-2.1e-5` | `0.0135` | `False` |
| `mtp.layers.0.mlp.up_proj.weight` | `[6144, 2048]` | `bf16` | `0.3379` | `9.2e-7` | `0.0127` | `False` |
| `mtp.layers.0.mlp.down_proj.weight` | `[2048, 6144]` | `bf16` | `0.5000` | `-5.1e-6` | `0.0105` | `False` |
| `mtp.norm.weight` | `[2048]` | `bf16` | `6.3125` | `2.8051` | `0.5045` | `False` |

> **关键发现**：
> 1. `mtp.pre_fc_norm_embedding.weight`（`mean = -0.43`）与 `mtp.pre_fc_norm_hidden.weight`（`mean = -0.28`）为负均值，直接印证了它们采用 **Zero-Centered RMSNorm（`1 + weight`）**。
> 2. `mtp.layers.0.self_attn.q_proj.weight` 形状为 `[4096, 2048]`（`4096 = 2 × 8 × 256`），证明 **MTP 层的全注意力同样启用了 Output Gate（`attn_output_gate=true`）**，可直接复用主干的 `Qwen3_5Attention`！

### 3.3 主干典型层键名（供 Phase 1 `loader.py` 映射参考）

- **非层权重（2 个）**：`model.language_model.embed_tokens.weight [248320, 2048] (bf16)`、`model.language_model.norm.weight [2048] (bf16)`
- **Linear Attention 层（每层 14 个张量，如 `layers.0.*`）**：
  - `input_layernorm.weight [2048] (bf16)`、`post_attention_layernorm.weight [2048] (bf16)`
  - `linear_attn.in_proj_qkv.weight [6144, 2048] (bf16)`、`linear_attn.in_proj_z.weight [2048, 2048] (bf16)`
  - `linear_attn.in_proj_a.weight [16, 2048] (bf16)`、`linear_attn.in_proj_b.weight [16, 2048] (bf16)`
  - `linear_attn.conv1d.weight [6144, 1, 4] (bf16)`、`linear_attn.dt_bias [16] (bf16)`
  - **`linear_attn.A_log [16] (float32)`**、**`linear_attn.norm.weight [128] (float32)`**（18 层合计 36 个 FP32 张量！）
  - `linear_attn.out_proj.weight [2048, 2048] (bf16)`
  - `mlp.{gate,up,down}_proj.weight (bf16)`
- **Full Attention 层（每层 11 个张量，如 `layers.3.*`）**：
  - `input_layernorm.weight [2048]`、`post_attention_layernorm.weight [2048]`
  - `self_attn.q_proj.weight [4096, 2048]`、`k_proj.weight [512, 2048]`、`v_proj.weight [512, 2048]`、`o_proj.weight [2048, 2048]`
  - `self_attn.q_norm.weight [256]`、`k_norm.weight [256]`
  - `mlp.{gate,up,down}_proj.weight`

---

## 4. `transformers` BF16 Golden Reference 与显存/速度基线

使用 `AutoModelForImageTextToText`（官方完整模型类，BF16，617/617 张量零缺失加载）在 RTX 5060 Laptop GPU 上跑通 3 组 Greedy（`do_sample=False`, `enable_thinking=False`）参考用例：

### 4.1 显存基线实测

| 指标 | 官方 `transformers`（含视觉塔） | 预期 `nano-vLLM`（跳过视觉塔） |
| --- | --- | --- |
| 加载后已分配显存 | `4,221.4 MiB` | `~3,589 MiB`（仅文本）/ `~3,705 MiB`（+ MTP） |
| 推理峰值已分配显存 | `4,317.3 MiB` | — |
| 推理峰值 PyTorch 预留显存 | `4,442.0 MiB` | 8150.6 MiB GPU 下仍余 **~3.3–3.5 GiB** 供 KV/GDN/Graph |

### 4.2 三组参考用例与性能基线（`B = 1`，Greedy）

| Case ID | Prompt Tokens | Step-0 Top-1 Token (`id` / `logit`) | 生成 Tokens | Prefill (ms) | 总耗时 (ms) | Decode 速率 (tok/s) | 输出摘要 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `math_short` | `30` | `"4"` (`19` / `27.875`) | `5` | `194.13` | `458.76` | `15.12` | `42<\|im_end\|>\n<\|endoftext\|>` |
| `python_fib` | `31` | ``"```"`` (`71093` / `27.375`) | `64` | `156.78` | `2,760.71` | **`24.19`** | 完整 `def fib(n):` Python 代码 |
| `kv_cache_bullets` | `28` | `"*"` (`9` / `25.875`) | `64` | `158.15` | `2,658.97` | **`25.19`** | 规范分点解释 KV Cache |

完整 `prompt_token_ids`、Step-0 Top-10 logits 与逐 token `completion_token_ids` 已固化在 [qwen3_5_2b_greedy_baseline.json](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/tests/fixtures/qwen3_5_2b_greedy_baseline.json)，供 Phase 1 数值对齐与 Phase 2 投机无损校验使用。

---

## 5. Phase 0 提前暴露的关键工程避坑点

1. **保留 36 个 FP32 参数**：`linear_attn.A_log` 与 `linear_attn.norm.weight` 在官方权重中是 `torch.float32`，在 `ModelRunner` 使用 `torch.set_default_dtype(bfloat16)` 构建模型时，这两个参数必须显式指定 `dtype=torch.float32`，避免精度损失。
2. **双 EOS Token ID 现象**：`tokenizer.eos_token_id` 为 `248046`（`<|im_end|>`），而 `text_config.eos_token_id` 为 `248044`（`<|endoftext|>`）。在 `math_short` 用例中模型先生成 `248046` 再生成 `\n` 和 `248044`；Phase 1 对照时应按统一 stop token（例如 `ignore_eos=True` 或对比至首个 `248046`）进行精确比对。
3. **`transformers` 性能基线仅 ~25 tok/s**：RTX 5060 Laptop 显存带宽下，3.7 GiB 权重理论带宽上限远高于 25 tok/s（瓶颈在 PyTorch Eager 逐层 GDN Python/Kernel Launch 开销），这为 Phase 3 的 Triton 融合算子 + CUDA Graph + Phase 2 的 MTP 投机解码留下了非常可观的实测加速空间！
4. **复现脚本**：
   - 下载脚本：[scripts/download_qwen3_5_2b.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/scripts/download_qwen3_5_2b.py)
   - 审计脚本：[scripts/audit_qwen3_5_2b.py](file:///c:/ElyAkasia/Project/nano-vLLM-Learning/scripts/audit_qwen3_5_2b.py)
