# nano-vLLM — Windows 原生 Qwen4-35B-A3B 异构推理引擎

本仓库基于 [`nano-vLLM`](https://github.com/GeeeekExplorer/nano-vllm) 定制演进，当前主交付线（`dev` 分支）为 **Windows 原生单卡单槽 Qwen4-35B-A3B（GSQ-RCO IQ3_XXS + Q8_0 PLE）异构推理引擎**；`Qwen3.5-2B` 与 `main` 分支保留历史基线。

> **完整独立检出交付与运维手册**：[docs/qwen4-windows-delivery.md](docs/qwen4-windows-delivery.md)（包含固定环境、二进制 SHA-256 锁定、API 与日志规范、四级回退与故障排查、Windows/WSL 能力矩阵）。更多文档索引见 [docs/README.md](docs/README.md)。

---

## 核心特性与实测基线（Windows 11 · RTX 5060 Laptop 8 GB）

- **固定运行环境**：Windows 11 · AMD Ryzen AI 7 H 350 · NVIDIA RTX 5060 Laptop 8 GB · 32 GiB RAM · Python `3.11.0` · PyTorch `2.9.1+cu128`（CUDA `12.8`）· NumPy `2.2.6` · GGML `b13735`（`ggml-cuda.dll` / `ggml-cpu-zen4.dll`）· 纯标准库 HTTP/SSE 服务（零额外 Web 框架依赖）。
- **吞吐与长上下文**：
  - **1K Q6 静态 B**：解码 `14.66–17.58 tok/s`（较 Q5 提速 `2.32×–2.68×`），6/6 Q1 任务通过，5 分钟 72/72 压测通过。
  - **8K / 16K（推荐日常）与 32K（已验证极限）**：满载解码 `12.74 / 13.25 / 11.88 tok/s`，多轮前缀复用续问 TTFT `552.2 / 631.9 / 949.4 ms`（`89.28× / 172.06× / 264.61×` 加速，冷热逐 token 一致），主机峰值显存 `5,691 / 5,807 / 6,382 MiB`。
- **Q8 本机服务实机验收（`c66db05` / `accepted_1230_q8_deliver_v3`）**：总耗时 `54.95 s`，峰值显存 `4,771 MiB`（空闲 `3,129 MiB`），最高 `48°C`；Q8 新增专项单测 `31` 项通过（`test_q8_serve.py` `22` 项 + `test_q8_deliver.py` `9` 项）。覆盖 Q6 `8192` 冷启动、离线重启（配置与 SHA-256 100% 一致）、Q5 `1024` 回退、思考模式 `reasoning_content` / `content` 分离（`</think>` token `248069`）与 SSE 多轮前缀复用、`max_completion_tokens` 与白名单外参数 `400` 拦截、断连回滚（强制校验 `request_id` + `499` / `client_disconnected`）、首块前 `504` / 流内 `timeout_error` 超时恢复、排队/429、Windows Job Object（`KILL_ON_JOB_CLOSE`）+ `taskkill /T /F` 无残留进程保障、无隐私诊断日志及全部 `returncode=0` 优雅停机。

---

## 入口总览

| 入口 | 路径 | 说明 |
| --- | --- | --- |
| **离线 CLI** | [scripts/qwen4_cli.py](scripts/qwen4_cli.py) | 默认 `--engine-mode q5 --max-len 1024`（兼容原型）；推荐 Q6 静态 B `8192`/`16384` + `--reuse-prefix --multi-turn` |
| **本机 HTTP/SSE 服务** | [scripts/qwen4_serve.py](scripts/qwen4_serve.py) | 默认监听 `127.0.0.1:8080`，默认 Q6 静态 B `8192`；提供 `GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（思考模式 `reasoning_content`/`content` 分离、`max_completion_tokens` 别名、白名单外参数 `400`）、排队/429、首块前 `504` / 流内 `timeout_error`、断连回滚、无隐私 `--diag-log` 与优雅停机 |
| **自动化交付验收** | [scripts/qwen4_q8_deliver.py](scripts/qwen4_q8_deliver.py) / [scripts/qwen4_q2_trials.ps1](scripts/qwen4_q2_trials.ps1) | 一键执行三段实机验收（`-Task q8`，Job Object `KILL_ON_JOB_CLOSE` + `taskkill /T /F` 防残留） |

---

## 快速开始（Windows 原生）

> 每次仅启动一个推理引擎进程。模型与运行时默认位于仓库上级目录 `../models/Qwen4-35B-A3B/` 与 `../runtime/b13735/win/`，详细目录与 SHA-256 锁定见 [docs/qwen4-windows-delivery.md](docs/qwen4-windows-delivery.md)。

### 1. 离线 CLI（推荐 Q6 静态 B 多轮前缀复用）

```powershell
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_cli.py --engine-mode q6 --expert-policy static-b --cache-mib 0 --threads 8 --prefill-chunk 128 --max-len 8192 --reuse-prefix --multi-turn --prompt "Remember access code ALPHA-91. Reply only OK." --prompt "What access code did I ask you to remember? Output only the code."
```

### 2. 本机 HTTP/SSE 服务（推荐 Q6 静态 B 8K）

```powershell
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_serve.py --host 127.0.0.1 --port 8080 --engine-mode q6 --expert-policy static-b --cache-mib 0 --threads 8 --prefill-chunk 128 --max-len 8192 --reuse-prefix --max-queue 1 --request-timeout 300 --diag-log .\qwen4_serve_diag.jsonl --ready-file .\qwen4_serve_ready.json
```

### 3. 自动化交付验收（Q8 三段实机验收）

```powershell
powershell -ExecutionPolicy Bypass -File scripts/qwen4_q2_trials.ps1 -Run q8_verify_01 -Task q8
```

---

## 四级回退速查

1. **降回 Q6 1K**（关闭长上下文与前缀复用）：`--engine-mode q6 --expert-policy static-b --cache-mib 0 --max-len 1024`
2. **一级回退至 Q5 原型**（`q5_bridge.dll`）：`--engine-mode q5 --max-len 1024`
3. **二级回退至 Windows 原生 `llama.cpp` 静态 B**：使用 `../runtime/b13735/win/` 下已验收原生可执行文件
4. **故障排查与能力边界**：显存准入、DLL SHA-256 校验（`--allow-unverified-binary`）、429/504、非 loopback 拦截及 Windows/WSL 支持矩阵，详见 [docs/qwen4-windows-delivery.md](docs/qwen4-windows-delivery.md)。

---

## 上游历史基线（`nano-vLLM`）

<p align="center">
<img width="240" src="assets/logo.png" alt="Nano-vLLM">
</p>

本仓库派生自轻量级 vLLM 实现 `nano-vLLM`（原始示例见 [example.py](example.py) 与 [bench.py](bench.py)，历史 `Qwen3.5-2B` 适配笔记见 [docs/README.md](docs/README.md)）。
