# Windows 原生 Qwen4-35B-A3B 推理引擎交付与运维手册

本文档面向独立检出本仓库（`dev` 分支）的使用者与运维人员，提供 **Windows 原生单卡单槽 Qwen4-35B-A3B（GSQ-RCO IQ3_XXS + Q8_0 PLE）异构推理引擎** 的固定运行环境、二进制锁定、离线 CLI、本机 HTTP/SSE 服务、自动化验收、日志规范与四级回退手册。

> **项目定位与分支说明**
> - 当前仓库基于 `nano-vLLM` 定制演进，主交付线为 `dev` 分支上的 Windows 原生单卡单槽 Qwen4-35B-A3B 异构推理引擎。
> - `Qwen3.5-2B` 与 `main` 分支保留历史基线（历史学习与适配文档见 [docs/README.md](README.md)）。

---

## 1. 固定硬件、运行环境与二进制锁定

### 1.1 已验证硬件与软件栈

| 项目 | 固定版本 / 规格 |
| --- | --- |
| 操作系统与硬件 | Windows 11 · AMD Ryzen AI 7 H 350 · NVIDIA RTX 5060 Laptop 8 GB · 32 GiB RAM |
| Python | `3.11.0` |
| PyTorch / CUDA | PyTorch `2.9.1+cu128`（CUDA `12.8`） |
| NumPy | `2.2.6` |
| 底层算子运行时 | GGML `b13735`（`ggml-cuda.dll` / `ggml-cpu-zen4.dll`） |
| HTTP/SSE 服务框架 | Python 纯标准库（`http.server.ThreadingHTTPServer`），**零额外 Web 框架依赖** |

### 1.2 预期目录布局

推理入口默认按仓库父目录自动解析外部资产（也可通过 `--model`、`--config-dir`、`--dll-dir` 显式覆盖）：

```text
<DeploymentRoot>/
├── .venvs/q2-win/Scripts/python.exe                 # 固定 Windows Python 3.11.0 虚拟环境
├── models/Qwen4-35B-A3B/
│   ├── GSQ-RCO-IQ3_XXS-Q8_0/                        # 锁定分片 GGUF 权重（必需资产）
│   │   ├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
│   │   ├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
│   │   └── verified.json
│   └── hf-metadata/                                 # 模型配置与分词器元数据（必需资产）
│       ├── config.json
│       ├── generation_config.json
│       ├── tokenizer-compat/tokenizer.json          # 或同级 tokenizer.json
│       └── metadata-lock.json
├── runtime/b13735/win/                              # GGML/CUDA 运行时与固定桥接二进制
├── runs/                                            # 自动化验收与压测运行产物目录
└── <repo>/                                          # 本仓库工作副本（或 git worktree）
```

> **提示**：当在独立 `git worktree` 中运行时，`scripts/qwen4_cli.py`、`scripts/qwen4_serve.py` 与 `scripts/qwen4_q2_trials.ps1` 会自动通过 `git rev-parse --git-common-dir` 回溯定位 `<DeploymentRoot>`；如将资产放置于其他路径，请显式传入 `--model`、`--config-dir` 与 `--dll-dir`。

### 1.3 固定桥接二进制 SHA-256 锁定

以下四个桥接/参考二进制位于 `../runtime/b13735/win/`。`qwen4_cli.py` 与 `qwen4_serve.py` 在加载模型前会自动校验所用 DLL 的 SHA-256，不匹配时默认拒绝启动：

| 文件名 | 用途 | 锁定 SHA-256 |
| --- | --- | --- |
| `q3_bridge.dll` | Q3/Q4 四层分组算子与对齐基线桥接 | `9e9e7183b370afdc1592932212a5cd074c40c6322d19b788a3960772a852ca68` |
| `q5_bridge.dll` | Q5 功能原型 / 一级回退引擎桥接 | `6736f12fa6b66d730bb40043b54ecb24e65f338ba6b972a32dad2de891f3768d` |
| `q6_bridge.dll` | Q6 主力静态 B 融合推理引擎桥接 | `a0658526df8ba58716fba60fd5196e60b2b47db4df07cb89e406b9be5c168b21` |
| `q7_ref.exe` | Q7 长上下文 Windows 原生参考可执行文件 | `2d2bd007c097758e2366c9431f60397458c0e73750329f88e3a841aca7cf68ec` |

可在 PowerShell 中手动复核：

```powershell
Get-FileHash ..\runtime\b13735\win\q3_bridge.dll, ..\runtime\b13735\win\q5_bridge.dll, ..\runtime\b13735\win\q6_bridge.dll, ..\runtime\b13735\win\q7_ref.exe -Algorithm SHA256
```

---

## 2. 入口区分与启动指南

本仓库提供三类清晰区分的入口脚本，**每次仅启动一个推理引擎进程**，避免单卡 8 GB 显存争抢。

| 入口脚本 | 定位 | 默认引擎与上下文 | 适用场景 |
| --- | --- | --- | --- |
| [scripts/qwen4_cli.py](../scripts/qwen4_cli.py) | 离线单进程 CLI | `--engine-mode q5 --max-len 1024`（向后兼容原型） | 离线单轮/多轮文本推理、固定 token ID 回归 |
| [scripts/qwen4_serve.py](../scripts/qwen4_serve.py) | 本机 OpenAI 兼容 HTTP/SSE 服务 | `--host 127.0.0.1 --port 8080 --engine-mode q6 --expert-policy static-b --max-len 8192` | 本机常驻对话服务、流式/非流式接入、多轮前缀复用 |
| [scripts/qwen4_q8_deliver.py](../scripts/qwen4_q8_deliver.py) / [scripts/qwen4_q2_trials.ps1](../scripts/qwen4_q2_trials.ps1) | 自动化交付验收 | Q6 `8192` 冷启动 + 离线重启 + Q5 `1024` 回退三段实机验收 | 交付前/变更后完整端到端回归与资源监控 |

### 2.1 离线 CLI（`scripts/qwen4_cli.py`）

1. **推荐日常：Q6 静态 B（8K 上下文 + 多轮前缀复用）**

```powershell
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_cli.py --engine-mode q6 --expert-policy static-b --cache-mib 0 --threads 8 --prefill-chunk 128 --max-len 8192 --reuse-prefix --multi-turn --prompt "Remember access code ALPHA-91. Reply only OK." --prompt "What access code did I ask you to remember? Output only the code."
```

2. **推荐长上下文：Q6 静态 B（16K 上下文 + 流式输出）**

```powershell
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_cli.py --engine-mode q6 --expert-policy static-b --cache-mib 0 --threads 8 --prefill-chunk 128 --max-len 16384 --reuse-prefix --multi-turn --stream --prompt "请记住代号 LUNA-27，只回复收到。" --prompt "刚才记住的代号是什么？只输出代号。"
```

3. **默认原型兼容模式（Q5 1K）**

```powershell
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_cli.py --engine-mode q5 --max-len 1024 --prompt "Compute 17 * 19. Output only the number."
```

> **关于专家缓存策略（`--expert-policy`）**
> - `static-b`（推荐默认）：配合 `--cache-mib 0`，支持最高 `--max-len 32768`（推荐日常 `8192` 或 `16384`）。
> - `static-gpu-layers` 与 `dynamic-cache`：**实验性策略**（仅限 `--engine-mode q6`，需指定 `--cache-mib 1..2048` 且上下文上限锁定为 `1024`），不建议用于日常生产。

### 2.2 本机 HTTP/SSE 服务（`scripts/qwen4_serve.py`）

1. **推荐启动命令（Q6 静态 B · 8K · 多轮前缀复用 · 排队与无隐私诊断日志）**

```powershell
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_serve.py --host 127.0.0.1 --port 8080 --engine-mode q6 --expert-policy static-b --cache-mib 0 --threads 8 --prefill-chunk 128 --max-len 8192 --reuse-prefix --max-queue 1 --request-timeout 300 --diag-log .\qwen4_serve_diag.jsonl --ready-file .\qwen4_serve_ready.json
```

2. **16K 日常长上下文服务启动**

```powershell
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_serve.py --host 127.0.0.1 --port 8080 --engine-mode q6 --expert-policy static-b --cache-mib 0 --threads 8 --prefill-chunk 128 --max-len 16384 --reuse-prefix --max-queue 1 --request-timeout 300
```

3. **服务特性与接口说明**
   - **默认绑定安全**：默认仅监听 `127.0.0.1:8080`；绑定非 loopback 地址（非 `127.0.0.1` / `localhost` / `::1`）默认拦截，须显式传 `--allow-non-loopback`。
   - **HTTP 路由**：
     - `GET /health`：返回服务状态（`ok` / `shutting_down`）、单槽占用（`busy`）、队列深度（`queue_depth` / `max_queue`）、运行时元信息（`engine_mode`、`dll_sha256`、`max_len`、`git_commit`、`python`/`torch`/`cuda`）及前缀复用统计（`prefix_session`）。
     - `GET /v1/models`：返回模型列表，固定模型 ID 为 `qwen4-35b-a3b`。
     - `POST /v1/chat/completions`：OpenAI 兼容接口，支持非流式与 SSE 流式（`stream: true`）；要求 `temperature: 0`（确定性 greedy）、`n: 1`；支持 `max_tokens` 与 `max_completion_tokens` 别名（默认 `256`，同时传入须一致）、`timeout_s`（上限为 `--request-timeout`，默认 `300` 秒）、`enable_thinking` 与 `ignore_eos`；白名单之外的未知或未实现参数（如 `enable_mtp`、`top_p`、`tools`）一律显式返回 `HTTP 400`。
     - **思考模式与前缀复用**：保留思考模式（`enable_thinking: true`），输出按 `</think>`（token `248069`）自动分离 `reasoning_content` 与 `content`；启用 `--reuse-prefix` 时，多轮请求在历史 `assistant` 消息中回传 `reasoning_content` + `content` 可命中前缀复用（未回传 `reasoning_content` 时自动闭合 `<think></think>`）。
   - **单槽并发与恢复机制**：
     - 同时只执行 1 个请求，最多允许 `--max-queue` 个请求排队，超出立即返回 `429 Too Many Requests`；
     - **超时状态码区分**：非流式请求或流式首块发出前发生超时，返回 `HTTP 504`（`timeout_error`）并中断生成；SSE 已开始输出后发生超时，保持 `HTTP 200`，通过流内 `timeout_error` 事件终止并释放槽位；
     - 客户端中途断开时主动取消生成并回滚单槽状态（日志记 `request_id` 与 `499` / `client_disconnected`），槽位恢复空闲后可继续服务；
     - 启用 `--reuse-prefix` 后，多轮对话在历史前缀一致时自动复用 KV/状态，显著降低续问 TTFT。
   - **优雅停机**：按 `Ctrl+C`（`SIGINT`）或向进程组发送 `CTRL_BREAK_EVENT`（`SIGBREAK` / `SIGTERM`），服务会拒绝新请求、中断在途推理、等待处理线程收尾并释放显存/DLL 资源，正常退出码为 `0`。

4. **客户端调用示例（PowerShell）**

```powershell
# 健康检查
Invoke-RestMethod http://127.0.0.1:8080/health

# 非流式对话请求
$body = @{
    model       = "qwen4-35b-a3b"
    temperature = 0
    max_tokens  = 64
    messages    = @(
        @{ role = "user"; content = "Compute 17 * 19. Output only the number." }
    )
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/v1/chat/completions -ContentType "application/json; charset=utf-8" -Body $body
```

5. **无隐私诊断日志（`--diag-log`）**
   - `qwen4_serve.py` 禁用 `BaseHTTPRequestHandler` 默认访问日志，不会输出原始请求行、请求头或用户输入。
   - 启用 `--diag-log <file.jsonl>` 后，每条请求仅追加一行 JSON，包含数值/枚举字段：`ts`、`request_id`（`chatcmpl-<32hex>`）、`path`（固定白名单或 `<unknown>`）、`status`、`prompt_tokens`、`completion_tokens`、`ttft_ms`、`decode_tok_s`、`total_ms`、`stop_reason`、`prefix_reused`、`reused_tokens`、`prefilled_tokens`、`error`（固定错误类型枚举），**零 prompt/回复正文泄露**。

### 2.3 自动化交付验收（`qwen4_q8_deliver.py` / `qwen4_q2_trials.ps1`）

推荐使用带宿主机显存/内存/温度采样与压力熔断的 PowerShell 包装入口执行完整 Q8 三段实机验收：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/qwen4_q2_trials.ps1 -Run q8_verify_01 -Task q8
```

`-Task q8` 验收器通过 Windows Job Object（`KILL_ON_JOB_CLOSE`）与 `taskkill /T /F` 保证异常或熔断退出时不残留推理进程；客户端断连验收强制校验诊断日志中的 `request_id` 与 `499` / `client_disconnected` 记录。

如需直接调用验收脚本（例如在自定义路径下单独验证，或加 `--skip-q5` 跳过第 3 段 Q5 回退验证）：

```powershell
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_q8_deliver.py --out ..\runs\q8\manual_01\measure --max-len 8192 --threads 8 --prefill-chunk 128 --max-queue 1
```

---

## 3. 实测性能与 Q8 实机验收摘要

以下数据均为 **Windows 11 原生 + NVIDIA RTX 5060 Laptop 8 GB** 实测结果：

### 3.1 推理吞吐、长上下文与前缀复用

| 配置档位 | 定位 | 满载解码速率 | 多轮前缀复用续问 TTFT | 相对冷预填充加速 | 主机峰值显存 | 稳定性与质量 |
| --- | --- | --- | --- | --- | --- | --- |
| Q6 静态 B · 1K | 基准档 | `14.66–17.58 tok/s`（较 Q5 提速 `2.32×–2.68×`） | — | — | — | 6/6 Q1 任务通过；5 分钟 72/72 压测通过 |
| Q6 静态 B · 8K | **推荐日常** | `12.74 tok/s` | `552.2 ms` | `89.28×` | `5,691 MiB` | 冷热逐 token 一致 |
| Q6 静态 B · 16K | **推荐日常** | `13.25 tok/s` | `631.9 ms` | `172.06×` | `5,807 MiB` | 冷热逐 token 一致 |
| Q6 静态 B · 32K | 已验证极限 | `11.88 tok/s` | `949.4 ms` | `264.61×` | `6,382 MiB` | 冷热逐 token 一致 |

### 3.2 Q8 本机服务三段实机验收（提交 `c66db05`）

- **整体验收指标（`accepted_1230_q8_deliver_v3`）**：总耗时 `54.95 s`，峰值显存 `4,771 MiB`（空闲 `3,129 MiB`），GPU 最高温度 `48°C`。
- **专项单元测试（31 项）**：Q8 新增专项单测共 `31` 项全部通过（`test_q8_serve.py` `22` 项 + `test_q8_deliver.py` `9` 项），覆盖思考模式（`enable_thinking: true`）`reasoning_content` / `content` 分离与真实分词器多轮前缀复用、`max_completion_tokens` 别名与未知参数 `400` 拒绝、SSE 输出后流内 `timeout_error` 事件、Windows Job Object 强杀回收与断连日志防假阳性。
- **三段真机实测覆盖（`accepted_1230_q8_deliver_v3`）**：
  1. **Boot 1 — Q6 `8192` 冷启动**：通过 `/health`、`/v1/models`、非流式质量题（`math` / 冻结 Q1 `block` / `zh`）、SSE 流式两轮前缀复用（`ALPHA-91`）、`400` 非法参数拦截（超长 / 非零 `temperature` / 多模态标记）、客户端断连回滚（强制校验 `request_id` + `499` / `client_disconnected` + `stop_reason=null` 与 `committed_tokens=0`）、首块前超时 `HTTP 504` 恢复、单槽排队 + `429` 快速拒绝，以及优雅停机（`returncode=0`）。
  2. **Boot 2 — Q6 `8192` 离线重启**：运行时配置与 DLL SHA-256 与 Boot 1 **100% 一致**，再次通过质量与 SSE 多轮前缀复用验证并优雅停机（`returncode=0`）。
  3. **Boot 3 — Q5 `1024` 一级回退**：通过回退链路启动、`/health`、质量题与优雅停机（`returncode=0`）。
- **进程清理与隐私审计**：Windows Job Object（`KILL_ON_JOB_CLOSE`）+ `taskkill /T /F` 保障熔断无残留推理进程；诊断日志全部通过严格白名单与敏感词检查，**零隐私泄露**。

---

## 4. 四级回退手册与故障排查

> **重要原则**：8 GB 显存下**每次仅允许启动一个引擎进程**。切换回退级别前，务必先确认上一个推理进程已完全退出且显存已释放。

### 级别 1：关闭长上下文与前缀复用 → Q6 1K

当 8K/16K/32K 显存余量紧张或怀疑前缀会话状态异常时，先降回 Q6 1K 无复用模式：

```powershell
# 离线 CLI
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_cli.py --engine-mode q6 --expert-policy static-b --cache-mib 0 --max-len 1024 --prompt "Compute 17 * 19. Output only the number."

# 本机服务
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_serve.py --host 127.0.0.1 --port 8080 --engine-mode q6 --expert-policy static-b --cache-mib 0 --max-len 1024
```

### 级别 2：一级回退 → Q5 功能原型（`q5_bridge.dll`）

若 `q6_bridge.dll` 融合路径异常，回退至已独立验收的 Q5 功能原型（自动使用 `q5_bridge.dll`，上限 `1024` tokens，不支持 `--reuse-prefix`）：

```powershell
# 离线 CLI
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_cli.py --engine-mode q5 --max-len 1024 --prompt "Compute 17 * 19. Output only the number."

# 本机服务
..\.venvs\q2-win\Scripts\python.exe -B scripts/qwen4_serve.py --host 127.0.0.1 --port 8080 --engine-mode q5 --max-len 1024
```

### 级别 3：二级回退 → 已验收 Windows 原生 `llama.cpp` 静态 B

若需脱离 Python 推理层，可直接回退至 `../runtime/b13735/win/` 下已验收的 Windows 原生 `llama.cpp`（`b13735`）静态 B 运行时（如 `llama-server.exe` / `q1_ref.exe` / `q7_ref.exe`）加载同一份锁定 GGUF 权重。

### 级别 4：常见故障排查清单

| 现象 / 报错 | 根因 | 处理办法 |
| --- | --- | --- |
| 启动报 `MemoryError`（`CUDA` / `RAM` / `commit` 不足）或 `Insufficient headroom` | 显存/内存准入检查未通过（存在残留 GPU 进程、浏览器/IDE 占用显存，或 `--max-len` 过高） | 关闭其他占显存程序并确认无残留 `python.exe` / `llama-server.exe`；用 `nvidia-smi` 核对可用显存；必要时按级别 1 降低 `--max-len` 至 `8192` 或 `1024` |
| 启动报 `Bridge SHA-256 mismatch` | `../runtime/b13735/win/` 下的 DLL 与锁定哈希不一致（被覆盖或本地重编译） | 优先恢复锁定版本 DLL 并用 `Get-FileHash` 核对第 1.3 节哈希；**仅在明确使用本地自编译桥接时**，显式附加 `--allow-unverified-binary` |
| HTTP 返回 `429`（`Server busy (single-slot queue full)`） | 单槽正在推理且等待队列已满（默认 `--max-queue 0` 不排队） | 串行发送请求，或按需调大 `--max-queue`（如 `--max-queue 1`），客户端配合退避重试 |
| HTTP 返回 `504`（`timeout_error`）或 SSE 流内返回 `timeout_error` 事件 | 非流式或流式首块发出前超时返回 `HTTP 504`（`timeout_error`）；SSE 已开始输出后超时保持 `HTTP 200` 并在流内发 `timeout_error` 事件终止并释放槽位 | 增大 `--request-timeout` / `timeout_s`，减少 `max_tokens` / `max_completion_tokens`，或开启 `--reuse-prefix` 加速多轮续问 |
| 启动报 `Non-loopback binding requires --allow-non-loopback` | 传入非本机回环 `--host` 被默认安全策略拦截 | 本机使用保持 `--host 127.0.0.1`；确需局域网暴露时须自行评估鉴权与防火墙风险后再显式加 `--allow-non-loopback` |

---

## 5. 已验证 / 未通过 / 未测试能力矩阵

| 能力 / 平台维度 | 状态 | 说明 |
| --- | --- | --- |
| **Windows 原生单槽文本推理（Q0–Q8）** | **已验证通过** | 覆盖 Q6 静态 B（1K/8K/16K/32K）、前缀复用、离线 CLI、本机 HTTP/SSE 服务、断连/超时/排队恢复、无隐私日志与 Q5 回退 |
| **WSL2 整模推理** | **未通过** | WSL2 环境下整模运行未通过；WSL 仅用于 Q0/Q1 CPU 回归，不作为交付运行环境 |
| **并发多槽（Multi-slot / Continuous Batching）** | **未实现 / 未测试** | 当前严格单槽架构，超出队列直接 429 |
| **任意前缀截断复用** | **未实现 / 未测试** | 仅支持单槽连续多轮前缀严格匹配复用，不支持任意中途截断重排复用 |
| **MTP 投机解码（`--enable-mtp`）** | **未实现 / 未测试** | CLI 显式拒绝 `--enable-mtp`；HTTP 服务对 `enable_mtp`、`top_p`、`tools` 等白名单外未知/未实现参数一律显式返回 `400` |
| **非 Greedy 采样（`temperature != 0` / `n != 1`）** | **未实现 / 未测试** | 服务与 CLI 仅支持确定性 greedy 解码（`temperature=0`、`n=1`） |
| **视觉 / 音频多模态（`--image` / `--video` / 媒体 token）** | **未实现 / 未测试** | CLI 与 HTTP 服务均会显式拦截并报错（400） |
