# VeriGraph

[English](README.md) | 中文

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1c3c3c.svg)](SDYJ_Agents/workflow/graph.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/hwfengcs/VeriGraph/actions/workflows/ci.yml/badge.svg)](https://github.com/hwfengcs/VeriGraph/actions/workflows/ci.yml)

**基于 LangGraph 的证据可溯源多智能体研究框架：内置 Human-in-the-Loop 断点审批、Trace v2 确定性回放与可复现评测门禁——无需任何 API Key，30 秒即可完整体验。**

> 市面上多数“Deep Research”开源项目只是串起不透明的 LLM 循环，容易规划漂移、编造引用、超时即崩溃。**VeriGraph** *(Python 包保持 `SDYJ_Agents` 兼容；CLI 命令提供 `verigraph` 与 `sdyj`)* 将多智能体研究建模为可审计的状态机：执行检索前通过 `interrupt_before` 门禁暂停审批并写入 SQLite Checkpoint，交付前对去重后的 `[E#]` 证据做三层引用完整性校验，每次运行产出可离线回放的 Trace v2 轨迹包。

---

## 30 秒零 Key 快速体验

不配置任何 LLM 或搜索 API Key，1 条命令在终端走完 **任务规划 -> HITL 人工审批/修改 -> 多源检索与去重 -> 引用校验拦截编造 ID -> Trace v2 离线回放**：

```bash
git clone https://github.com/hwfengcs/VeriGraph.git
cd VeriGraph
pip install -e ".[dev]"

# 1. 交互式 Zero-Key Demo（可在 HITL 门禁选择批准或输入反馈修改计划）
python main.py demo

# 2. 非交互快速体验（加 --simulate-revision 可自动演示一次“拒绝 -> 修改计划 -> 再审批”回环）
python main.py demo --auto-approve

# 3. 运行 6 场景离线确定性护栏消融基准
python main.py benchmark ablation

# 4. 离线确定性回放仓库内置的 Trace v2 运行记录
python main.py replay examples/sample_trace.json
```

---

## LangGraph 状态机架构

以下拓扑严格对应 [SDYJ_Agents/workflow/graph.py](SDYJ_Agents/workflow/graph.py) 与 [SDYJ_Agents/workflow/nodes.py](SDYJ_Agents/workflow/nodes.py) 的真实实现：

```mermaid
flowchart TD
    START([START]) --> COORD["Coordinator<br/>(意图分类与状态初始化)"]
    COORD --> C_EDGE{should_continue_to_planner}
    C_EDGE -->|GREETING / INAPPROPRIATE| END_SIMPLE([END: 直接回复])
    C_EDGE -->|RESEARCH| PLAN["Planner<br/>(create_research_plan / modify_plan)"]
    PLAN --> HITL[["HITL 中断门禁<br/>interrupt_before=['human_review']<br/>SqliteSaver 持久化 Checkpoint"]]
    HITL --> REVIEW["human_review<br/>(批准或附带 user_feedback 驳回)"]
    REVIEW --> H_EDGE{should_continue_research}
    H_EDGE -->|plan_approved = False| PLAN
    H_EDGE -->|plan_approved = True| RES["Researcher<br/>(Tavily / arXiv / MCP + URL 去重 -> E1..En)"]
    RES --> R_EDGE{should_generate_report<br/>基于真实证据摘要 + 任务进度 + 迭代预算}
    R_EDGE -->|证据不足且仍有待办任务| RES
    R_EDGE -->|证据充分 / 达上限 / 降级| RAP["Rapporteur + 引用护栏<br/>(相关性预算裁剪 -> 内联 [E#] -> validate_citations)"]
    RAP --> END_DONE([END: 报告 + Trace v2 + SqliteSaver 轨迹包])
```

完整的架构权衡、防幻觉设计与当前局限分析见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 可复现护栏评测（6 场景 Ablation）

项目内置 6 条复杂研究场景 Golden Dataset（[SDYJ_Agents/evaluation/scenarios.py](SDYJ_Agents/evaluation/scenarios.py)）与 3 组配置自动对照脚本（[SDYJ_Agents/evaluation/ablation.py](SDYJ_Agents/evaluation/ablation.py)）。

> **诚实评测范围说明（`offline_deterministic_guardrail_benchmark`）：** 下表由**离线确定性模式**实测生成——使用固定多源检索 fixture 与确定性模拟响应（刻意注入编造引用 `[E99]`/`[E42]` 以及工具/LLM 故障），用于验证**工程护栏机制**（URL 归一去重、事后引用剥离、故障降级、Trace 完整性与回放确定性），**不代表真实 LLM 的推理能力对比**。传入 `--live` 即可用真实模型在同一套 6 场景上复现评测。

| 系统配置 | 综合分 | 引用有效率 | 残留编造 ID 数 | 正文证据覆盖率 | 关键结论引用率 | Trace 完整性 | 平均证据条数 | 平均 Token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-Pass Baseline (Unverified) | 0.6830 | 47.14% | 16 | 91.67% | 0.00% | 80.00% | 2.67 | N/A (offline) |
| Multi-Agent (No Dedup / No Citation Guard) | 0.9121 | 82.47% | 18 | 85.00% | 95.83% | 100.00% | 4.00 | N/A (offline) |
| **VeriGraph Full (Dedup + Citation Guard + Retry)** | **0.9465** | **100.00%** | **0** | **93.33%** | **95.83%** | **100.00%** | **3.50** | N/A (offline) |

不运行代码也可以直接审阅仓库中固化的真实运行产物：

- 6 场景消融对比完整报告：[evals/results/offline_guardrail_ablation.md](evals/results/offline_guardrail_ablation.md) | [JSON 原始数据](evals/results/offline_guardrail_ablation.json)
- 真实生成的带可点击 URL 溯源报告：[examples/sample_report.md](examples/sample_report.md)
- 可离线确定性回放的 Trace v2 样本：[examples/sample_trace.json](examples/sample_trace.json)
- 6 场景 CI 门禁汇总（含 2 次确定性复跑校验）：[examples/eval_summary.json](examples/eval_summary.json)

---

## 核心工程特性

- **三层引用完整性管道**（[SDYJ_Agents/utils/evidence.py](SDYJ_Agents/utils/evidence.py)）：按相关性与字符预算筛选证据入模（`select_evidence_for_prompt`）→ Prompt 强制内联标注 `[E#]` 并计量启发式兜底比例 → 交付前执行 `validate_citations()` 剥离全部编造 ID，且覆盖率指标显式剔除参考文献列表以防自充。
- **HITL 中断门禁与 SQLite 断点续跑**（[SDYJ_Agents/workflow/graph.py](SDYJ_Agents/workflow/graph.py)）：通过 `interrupt_before=["human_review"]` 在检索前暂停等待人工批准或修订；每次 `research` 落盘 `outputs/runs/<run-id>/checkpoint.sqlite`，崩溃或中断后可用 `python main.py resume <run-id>` 续跑。
- **分级容错与可见降级**（[SDYJ_Agents/utils/llm_retry.py](SDYJ_Agents/utils/llm_retry.py)）：`InstrumentedLLM` 对 429/超时/5xx 执行指数退避重试且保持 1 次逻辑调用对应 1 条 trace 记录；永久错误在任务级与章节级降级并显式写入 `degraded_events`。
- **Trace v2 与 Prompt-Hash 确定性回放**（[SDYJ_Agents/utils/tracing.py](SDYJ_Agents/utils/tracing.py)、[SDYJ_Agents/replay.py](SDYJ_Agents/replay.py)）：输出 `trace.json`、`events.jsonl`、`state.final.json`（崩溃时为 `state.partial.json`）及 `replay_cache`；回放时对去除 `CURRENT_TIME` 的 prompt 做 SHA-256 哈希匹配，代码调整调用顺序也能稳定复现。
- **统一多 Provider Token 观测**：DeepSeek、OpenAI、Claude、Gemini 四家适配器统一上报 `last_usage` 并在 trace 汇总中聚合 `total_tokens`。

---

## 完整配置运行真实研究

### 1. 配置 `.env`

```bash
cp .env.example .env    # Windows PowerShell: Copy-Item .env.example .env
```

只需填入 **1 个** LLM Provider Key（未使用的留空即可）：

```dotenv
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...

# 可选：启用 Tavily 网页检索（arXiv 无需 Key 即可使用）
TAVILY_API_KEY=tvly-...
```

### 2. 运行真实研究、续跑与在线评测

```bash
# 执行真实研究（会在 HITL 节点暂停等待确认）
verigraph research "对比 LangGraph、AutoGen 和 CrewAI 在生产级研究 Agent 中的工程取舍"
# 或使用 python main.py research "..." / sdyj research "..."

# 从 SQLite Checkpoint 续跑中断的任务
python main.py resume <run-id>

# 查看 Trace v2 时间线或对比两次运行差异
python main.py inspect-run <run-id> --timeline
python main.py diff-runs <run-a> <run-b>

# 使用真实模型运行 6 场景 Benchmark 或 3 组 Ablation 对照
python main.py benchmark run --live --provider deepseek --model deepseek-chat --scenario agent_reliability_hard
python main.py benchmark ablation --live --provider deepseek --model deepseek-chat
```

如需同时接入真实检索链路，追加 `--live-search` 参数。

---

## 测试与 CI

全部单元测试离线运行，无需任何 API Key：

```bash
ruff check SDYJ_Agents tests
pytest
```

CI 流水线（[.github/workflows/ci.yml](.github/workflows/ci.yml)）在 Python 3.10–3.12 上自动执行 `ruff`、`pytest`、`demo --simulate-revision`、`replay examples/sample_trace.json`、`benchmark run --fail-under 0.75 --determinism-repeats 2` 与 `benchmark ablation`。

---

## 文档导航

| 文档 | 内容说明 |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 工程架构深度复盘：LangGraph 选型与状态语义、防幻觉校验、断点续跑与已知局限 |
| [docs/trace-replay.md](docs/trace-replay.md) | Trace v2 数据格式、Prompt-Hash 回放机制、`inspect-run` / `diff-runs` / `resume` |
| [docs/benchmark.md](docs/benchmark.md) | Benchmark 门禁、阈值配置、确定性检验与 `--live` 用法 |
| [docs/evaluation.md](docs/evaluation.md) | 评测维度、指标定义与双轨 LLM-as-judge 忠实度评分 |
| [ROADMAP.md](ROADMAP.md) | v0.1–v0.6 已交付里程碑与 v0.7 演进方向 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 开发规范与贡献指南 |

## License

MIT，详见 [LICENSE](LICENSE)。
