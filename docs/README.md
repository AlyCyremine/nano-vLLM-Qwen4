# nano-vLLM-Learning 文档目录

本目录用于存放 `Qwen3.5-2B` 分支上的所有设计方案、架构分析、算子实现笔记与实验报告。

## 文档索引

| 文档 | 说明 | 状态 |
| --- | --- | --- |
| [Qwen3.5-2B 适配与 AI Infra 学习方案](qwen3_5_2b_adaptation_plan.md) | 总体技术方案、显存预算、分阶段里程碑、算子融合路线与 MTP 投机解码实验设计 | 已完成 |
| [Phase 0：模型审计、权重核验与显存基线](01_model_audit_and_vram.md) | WSL2/RTX 5060 环境核验、632 张量与 15 MTP 权重审计、`transformers` BF16 Golden Reference | 已完成 |
| [Phase 1：混合架构适配、状态管理与数值对齐](02_hybrid_architecture_and_state.md) | Qwen3.5-2B 混合主干接入（18 GDN + 6 Full Attn）、`StateManager` 生命周期、6 项全量验证与 Baseline 0 实测 | 已完成 |
| [Phase 2：原生 MTP 投机解码与混合状态回滚](03_mtp_speculative_decoding.md) | 原生 MTP 权重实证、Zero-Replay 18 层 GDN 状态提交、无损 Greedy/Stochastic 验证与 $K=0..4$ 实测加速 | 已完成 |

## 后续规划文档（按里程碑产出）

- `04_triton_kernels_and_fusion.md`：Phase 3 Triton 算子实现、算子融合与 Roofline Profiling 分析
- `05_acceptance_rate_vs_speed_report.md`：Phase 4 接受率与生成速率关系实验报告（含理论建模与实测拟合）
