"""Evaluation runner for canned and live-LLM scenarios."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ..agents.coordinator import Coordinator
from ..agents.planner import Planner
from ..agents.rapporteur import Rapporteur
from ..agents.researcher import Researcher
from ..llm.base import BaseLLM
from ..llm.factory import LLMFactory
from ..utils.config import load_config_from_env
from ..utils.llm_retry import RetryPolicy, TransientLLMError
from ..utils.tracing import (
    InstrumentedLLM,
    create_run_trace,
    finalize_trace,
    merge_trace_state,
    save_trace,
)
from ..workflow.graph import ResearchWorkflow
from .judge import run_faithfulness_judge
from .metrics import apply_thresholds, evaluate_state
from .scenarios import HARD_SCENARIOS, get_scenario


class CannedSearchTool:
    """A deterministic retrieval tool for reproducible evaluation."""

    def __init__(self, source: str, scenario: Dict[str, Any]):
        self.source = source
        self.scenario = scenario
        self.call_count = 0

    def search(self, query: str, **kwargs) -> Dict[str, Any]:
        self.call_count += 1
        for forced in self.scenario.get("forced_errors", {}).get(self.source, []):
            if forced.get("query_contains", "").lower() in query.lower():
                return {
                    "query": query,
                    "source": self.source,
                    "results": [],
                    "timestamp": datetime.now().isoformat(),
                    "error": forced.get("error", "forced retrieval error"),
                }

        results = self.scenario.get("canned_results", {}).get(self.source, [])
        return {
            "query": query,
            "source": self.source,
            "results": [dict(item) for item in results],
            "timestamp": datetime.now().isoformat(),
            "total_results": len(results),
        }


def _build_canned_responses() -> Dict[str, str]:
    """Canned responses keyed by the stable ``[PROMPT_ID: ...]`` template marker.

    Keeping the mapping marker-based (instead of matching template wording)
    lets prompt text evolve without silently changing offline benchmarks;
    tests/test_prompt_markers.py enforces the pairing.
    """
    plan_json = json.dumps(
        {
            "research_goal": "Evaluate a complex agent system with traceable evidence",
            "sub_tasks": [
                {
                    "task_id": 1,
                    "description": "Collect evidence for agent evaluation metrics",
                    "search_queries": ["agent evaluation trace evidence citation latency cost"],
                    "sources": ["tavily", "arxiv"],
                    "priority": 1,
                },
                {
                    "task_id": 2,
                    "description": "Analyze tool failure, retry, fallback, and human approval",
                    "search_queries": ["tool timeout retry duplicate dedup fallback human review"],
                    "sources": ["tavily", "arxiv"],
                    "priority": 2,
                },
            ],
            "completion_criteria": (
                "Report must cover evidence, citation grounding, trace, latency, cost, "
                "tool reliability, ablation, and human control."
            ),
            "estimated_iterations": 2,
        }
    )
    themes_json = json.dumps(
        {
            "themes": [
                {
                    "name": "评测指标体系",
                    "key_points": [
                        "Agent 评测应覆盖 evidence、citation、trace、latency、cost 与 tool success，而不是只看最终答案。[E1]",
                        "Ablation study 可以比较人工审批、去重、重试和证据引用对整体可靠性的贡献。[E2]",
                    ],
                },
                {
                    "name": "工具可靠性治理",
                    "key_points": [
                        "工具 timeout、duplicate URL、空结果和低质量来源都应进入 trace，并由 fallback 策略处理。[E3]",
                        "Human review 适合放在高成本检索或不可逆工具调用之前，用来降低错误计划的执行成本。[E2]",
                    ],
                },
            ]
        },
        ensure_ascii=False,
    )
    html_report = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-CN">\n'
        '<head><meta charset="UTF-8"><title>研究报告</title></head>\n'
        "<body>\n"
        "<h1>研究报告</h1>\n"
        "<section><h2>执行摘要</h2><p>评测方案覆盖计划、检索、证据与审批环节 [E1]。</p></section>\n"
        "<section><h2>核心发现</h2><ul><li>评测应覆盖 evidence 与 trace [E1]</li>"
        "<li>Human review 控制高成本检索 [E2]</li></ul></section>\n"
        "<section><h2>深度分析</h2><p>以 trace 为主线串联调用与证据 [E1][E2]。</p></section>\n"
        "<section><h2>来源概览</h2><p>见参考资料。</p></section>\n"
        "<section><h2>参考资料</h2><ol><li>[E1]</li><li>[E2]</li></ol></section>\n"
        "<section><h2>结论</h2><p>以 trace 驱动评测，人工审批作为控制阀。</p></section>\n"
        "</body>\n"
        "</html>"
    )
    return {
        "[PROMPT_ID: coordinator_classify_query]": "RESEARCH",
        "[PROMPT_ID: planner_create_plan]": plan_json,
        "[PROMPT_ID: planner_modify_plan]": plan_json,
        "[PROMPT_ID: planner_evaluate_context]": "YES",
        "[PROMPT_ID: rapporteur_summarize]": (
            "本评测方案将研究型 Agent 拆解为计划、检索、证据归一化、报告合成和人工审批五个环节 [E1]。"
            "核心指标包括 evidence coverage、citation density、tool success rate、latency、cost、"
            "trace completeness 和 ablation gain [E2]。"
        ),
        "[PROMPT_ID: rapporteur_organize_info]": themes_json,
        "[PROMPT_ID: rapporteur_synthesized_analysis]": (
            "### 评测设计\n"
            "应以 trace 为主线，把每个 LLM 调用、工具调用、错误和证据项串起来 [E1]。"
            "Ablation study 分别关闭人工审批、URL 去重、失败恢复和引用约束，比较成功率、成本与延迟变化 [E2]。\n\n"
            "### 上线门槛\n"
            "建议设置 citation coverage、tool success rate、latency SLO 和人工复核通过率阈值 [E3]。"
        ),
        "[PROMPT_ID: rapporteur_conclusion]": (
            "Agent 上线前需要同时证明答案质量、证据可靠性和工程可观测性。"
            "建议以 trace 驱动评测，用 ablation 验证关键机制，并把人工审批作为高风险任务的控制阀。"
        ),
        "[PROMPT_ID: rapporteur_generate_html]": html_report,
        "[PROMPT_ID: judge_faithfulness]": json.dumps(
            {
                "default_verdict": "supported",
                "verdicts": [
                    {
                        "claim_index": 1,
                        "verdict": "partial",
                        "reason": "canned partial verdict for deterministic offline scoring",
                    }
                ],
            }
        ),
    }


def _build_scenario_responses(scenario: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """Return scenario-aware canned responses keyed by ``[PROMPT_ID: ...]``.

    Falls back to the default response map when no scenario is provided so
    ``FakeEvalLLM()`` keeps its exact marker contract.
    """
    base = _build_canned_responses()
    if not scenario:
        return base

    scenario_id = scenario.get("id")
    if scenario_id == "mcp_rag_ops_hard":
        plan_json = json.dumps(
            {
                "research_goal": "Design pre-launch evaluation gates for an MCP + RAG support agent",
                "sub_tasks": [
                    {
                        "task_id": 1,
                        "description": "Audit MCP tool boundaries, RAG retrieval freshness, and privacy/refusal tests",
                        "search_queries": ["mcp rag privacy refusal acceptance trace"],
                        "sources": ["tavily", "arxiv"],
                        "priority": 1,
                    },
                    {
                        "task_id": 2,
                        "description": "Define latency SLO, cost budget, and trace schema acceptance thresholds",
                        "search_queries": ["customer support agent slo cost budget trace acceptance"],
                        "sources": ["tavily", "arxiv"],
                        "priority": 2,
                    },
                ],
                "completion_criteria": (
                    "Cover mcp, rag, privacy, refusal, slo, cost, trace, and acceptance gates."
                ),
                "estimated_iterations": 2,
            }
        )
        themes_json = json.dumps(
            {
                "themes": [
                    {
                        "name": "MCP 工具边界与隐私拒答",
                        "key_points": [
                            "MCP 协议规范工具输入输出与错误边界，RAG 客服场景必须覆盖 privacy 与 refusal 正确性测试。[E1][E2]",
                            "监管行业助手需联合评估检索新鲜度、隐私泄露防护与拒答行为。[E3]",
                        ],
                    },
                    {
                        "name": "SLO、成本预算与 Trace 验收门槛",
                        "key_points": [
                            "上线前 acceptance 门禁需绑定 latency SLO、cost budget 与 trace schema 完整性。[E2]",
                            "每个 CRM、工单与知识库调用都应记录至 trace 以便回放与审计。[E1][E3]",
                        ],
                    },
                ]
            },
            ensure_ascii=False,
        )
        base.update(
            {
                "[PROMPT_ID: planner_create_plan]": plan_json,
                "[PROMPT_ID: planner_modify_plan]": plan_json,
                "[PROMPT_ID: rapporteur_summarize]": (
                    "面向客服知识库的 MCP+RAG Agent 上线前评测需覆盖 mcp 工具边界、rag 忠实度、"
                    "privacy 泄露检测、refusal 拒答正确性、latency SLO 与 cost 预算 [E1][E2]。"
                    "所有工具与检索步骤通过统一 trace schema 留痕并执行 acceptance 门槛检查 [E3]。"
                ),
                "[PROMPT_ID: rapporteur_organize_info]": themes_json,
                "[PROMPT_ID: rapporteur_synthesized_analysis]": (
                    "### MCP+RAG 评测矩阵\n"
                    "结合 MCP 架构边界与受监管领域的 RAG 评测实践，应将 privacy、refusal、SLO 与 cost "
                    "纳入同一验收门禁（acceptance gate） [E1][E2][E3]。"
                ),
            }
        )
        return base

    if scenario_id == "multi_agent_architecture_tradeoffs":
        plan_json = json.dumps(
            {
                "research_goal": "Compare LangGraph, AutoGen, and CrewAI for production research workflows",
                "sub_tasks": [
                    {
                        "task_id": 1,
                        "description": "Evaluate LangGraph stateful checkpoints, HITL gates, and cost control",
                        "search_queries": ["LangGraph checkpoint human approval cost control"],
                        "sources": ["tavily", "arxiv"],
                        "priority": 1,
                    },
                    {
                        "task_id": 2,
                        "description": "Audit citation grounding, evidence tracing, and deterministic replay",
                        "search_queries": ["citation grounding trace replay multi-agent eval"],
                        "sources": ["tavily", "arxiv"],
                        "priority": 2,
                    },
                ],
                "completion_criteria": (
                    "Cover langgraph, checkpoint, human review, citation, trace, replay, evidence, and cost."
                ),
                "estimated_iterations": 2,
            }
        )
        themes_json = json.dumps(
            {
                "themes": [
                    {
                        "name": "State Control & Human-in-the-Loop Checkpoints",
                        "key_points": [
                            "LangGraph uses explicit state transitions, durable checkpoints, and human interrupts to bound agent behavior [E1].",
                            "Pre-retrieval human approval gates cut wasted tool cost and catch plan drift early [E3].",
                        ],
                    },
                    {
                        "name": "Traceability, Replay, and Citation Grounding",
                        "key_points": [
                            "Structured traces capture latency, tool calls, and cost signals for deterministic offline replay [E2].",
                            "Stable evidence IDs with post-generation citation validation prevent unsupported claims [E4].",
                        ],
                    },
                ]
            }
        )
        base.update(
            {
                "[PROMPT_ID: planner_create_plan]": plan_json,
                "[PROMPT_ID: planner_modify_plan]": plan_json,
                "[PROMPT_ID: rapporteur_summarize]": (
                    "LangGraph differentiates itself from conversational multi-agent loops through "
                    "explicit checkpoint persistence, pre-execution human approval gates, and bounded "
                    "cost control [E1][E3]. Combining structured trace spans with evidence-grounded "
                    "citation validation enables deterministic replay in CI [E2][E4]."
                ),
                "[PROMPT_ID: rapporteur_organize_info]": themes_json,
                "[PROMPT_ID: rapporteur_synthesized_analysis]": (
                    "### Orchestration & Checkpointing\n"
                    "LangGraph checkpoints and human review gates prevent runaway loops and lower cost [E1][E3].\n\n"
                    "### Observability & Grounding\n"
                    "Deterministic replay over recorded traces plus evidence citation checks anchor regressions [E2][E4]."
                ),
                "[PROMPT_ID: rapporteur_conclusion]": (
                    "Production research agents benefit most from explicit state machines, durable "
                    "checkpoints, grounded evidence IDs, and deterministic replayable benchmarks."
                ),
            }
        )
        return base

    if scenario_id == "citation_hallucination_stress":
        plan_json = json.dumps(
            {
                "research_goal": "Stress-test citation validation, duplicate URL handling, and hallucination auditing",
                "sub_tasks": [
                    {
                        "task_id": 1,
                        "description": "Audit citation validation and hallucination stripping under noisy sources",
                        "search_queries": ["citation validation hallucination audit grounding"],
                        "sources": ["tavily", "arxiv"],
                        "priority": 1,
                    },
                    {
                        "task_id": 2,
                        "description": "Verify duplicate URL canonicalization and traceable evidence graphs",
                        "search_queries": ["duplicate evidence dedup traceable synthesis"],
                        "sources": ["tavily", "arxiv"],
                        "priority": 2,
                    },
                ],
                "completion_criteria": (
                    "Cover citation, validation, duplicate URLs, evidence grounding, hallucination, trace, and audit."
                ),
                "estimated_iterations": 2,
            }
        )
        fabricated_tag = " [E99][E42]" if scenario.get("inject_fabricated_citations") else ""
        themes_json = json.dumps(
            {
                "themes": [
                    {
                        "name": "Citation Validation & Hallucination Control",
                        "key_points": [
                            f"Deterministic post-generation validation strips fabricated citation IDs before delivery [E1]{fabricated_tag}.",
                            "Automated ID verification paired with claim auditing detects both syntax and semantic hallucination [E3].",
                        ],
                    },
                    {
                        "name": "Duplicate Canonicalization & Trace Auditability",
                        "key_points": [
                            "Canonical URL deduplication stops mirror pages from inflating evidence counts or skewing coverage [E2].",
                            "Linking claims to stable evidence records in traces supports reproducible CI audit gates [E4].",
                        ],
                    },
                ]
            }
        )
        base.update(
            {
                "[PROMPT_ID: planner_create_plan]": plan_json,
                "[PROMPT_ID: planner_modify_plan]": plan_json,
                "[PROMPT_ID: rapporteur_summarize]": (
                    f"Multi-source research pipelines require URL duplicate canonicalization, "
                    f"evidence grounding, and post-generation citation validation to prevent "
                    f"hallucination [E1][E2]{fabricated_tag}. Recording evidence provenance in traces "
                    f"makes every citation audit reproducible [E3][E4]."
                ),
                "[PROMPT_ID: rapporteur_organize_info]": themes_json,
                "[PROMPT_ID: rapporteur_synthesized_analysis]": (
                    "### Hallucination & Duplicate Stress Analysis\n"
                    f"Mirror URLs create duplicate evidence unless normalized early [E2]. "
                    f"Post-generation validation catches fabricated IDs{fabricated_tag} and preserves "
                    f"strict grounding across trace-backed audits [E1][E3][E4]."
                ),
                "[PROMPT_ID: rapporteur_conclusion]": (
                    "Combining URL deduplication with deterministic citation validation eliminates "
                    "fabricated reference IDs while preserving full trace auditability."
                ),
            }
        )
        return base

    return base


class FakeEvalLLM(BaseLLM):
    """Deterministic LLM used for offline eval smoke tests.

    ``failures`` injects per-marker exceptions (transient or permanent) to
    exercise the retry and graceful-degradation paths inside benchmarks.
    """

    def __init__(
        self,
        failures: Optional[List[Dict[str, Any]]] = None,
        scenario: Optional[Dict[str, Any]] = None,
        inject_fabricated_citations: bool = False,
    ):
        super().__init__(api_key="fake", model="fake-eval-llm")
        self.last_usage = None
        effective_scenario = dict(scenario) if scenario else None
        if effective_scenario is not None and inject_fabricated_citations:
            effective_scenario["inject_fabricated_citations"] = True
        self.responses = _build_scenario_responses(effective_scenario)
        if inject_fabricated_citations and (
            effective_scenario is None
            or effective_scenario.get("id") != "citation_hallucination_stress"
        ):
            self.responses["[PROMPT_ID: rapporteur_summarize]"] = (
                self.responses["[PROMPT_ID: rapporteur_summarize]"] + " [E99]"
            )
            self.responses["[PROMPT_ID: rapporteur_synthesized_analysis]"] = (
                self.responses["[PROMPT_ID: rapporteur_synthesized_analysis]"] + " [E42]"
            )
        self.failures = [
            {
                "marker": spec["marker"],
                "remaining": int(spec.get("fail_times", 1)),
                "transient": bool(spec.get("transient", True)),
            }
            for spec in (failures or [])
        ]

    def generate(self, prompt: str, **kwargs) -> str:
        for spec in self.failures:
            if spec["remaining"] > 0 and spec["marker"] in prompt:
                spec["remaining"] -= 1
                if spec["transient"]:
                    raise TransientLLMError(
                        f"injected transient failure for {spec['marker']}"
                    )
                raise RuntimeError(
                    f"injected permanent failure (invalid request) for {spec['marker']}"
                )
        for marker, response in self.responses.items():
            if marker in prompt:
                return response
        return "YES"

    def stream_generate(self, prompt: str, **kwargs):
        yield self.generate(prompt, **kwargs)


def _select_scenarios(scenario_ids: Optional[Iterable[str]], max_scenarios: Optional[int]) -> List[Dict[str, Any]]:
    if scenario_ids:
        selected = [get_scenario(scenario_id) for scenario_id in scenario_ids]
    else:
        selected = list(HARD_SCENARIOS)
    if max_scenarios:
        selected = selected[:max_scenarios]
    return selected


def _create_llm(
    live: bool,
    provider: str,
    model: Optional[str],
    trace: Dict[str, Any],
    scenario: Optional[Dict[str, Any]] = None,
) -> BaseLLM:
    if not live:
        # Zero-delay retries keep offline fault-injection scenarios fast while
        # still exercising the production retry path.
        offline_policy = RetryPolicy(max_retries=2, base_delay=0.0)
        failures = (scenario or {}).get("llm_failures")
        return InstrumentedLLM(
            FakeEvalLLM(failures=failures, scenario=scenario),
            trace,
            retry_policy=offline_policy,
        )

    env_cfg = load_config_from_env()
    provider = provider or env_cfg.llm.provider
    model = model or env_cfg.llm.model
    llm_kwargs = {"temperature": env_cfg.llm.temperature}
    if env_cfg.llm.max_tokens:
        llm_kwargs["max_tokens"] = env_cfg.llm.max_tokens
    llm = LLMFactory.create_llm(
        provider=provider,
        api_key=env_cfg.llm.api_key,
        model=model,
        **llm_kwargs,
    )
    retry_policy = RetryPolicy(
        max_retries=env_cfg.llm.max_retries,
        base_delay=env_cfg.llm.retry_base_delay,
    )
    return InstrumentedLLM(llm, trace, retry_policy=retry_policy)


def _run_one_scenario(
    scenario: Dict[str, Any],
    live: bool,
    provider: str,
    model: Optional[str],
    live_search: bool,
    max_iterations: int,
    output_format: str,
    output_dir: str,
    threshold_overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    trace = create_run_trace(
        query=scenario["query"],
        provider=provider if live else "fake",
        model=model if live else "fake-eval-llm",
        mode="eval",
        scenario_id=scenario["id"],
    )
    llm = _create_llm(live=live, provider=provider, model=model, trace=trace, scenario=scenario)

    coordinator = Coordinator(llm)
    planner = Planner(llm)
    researcher = Researcher(llm)
    if not live_search:
        researcher.tavily = CannedSearchTool("tavily", scenario)
        researcher.arxiv = CannedSearchTool("arxiv", scenario)
        researcher.mcp = None
    else:
        env_cfg = load_config_from_env()
        researcher = Researcher(
            llm=llm,
            tavily_api_key=env_cfg.search.tavily_api_key,
            mcp_server_url=env_cfg.search.mcp_server_url,
            mcp_api_key=env_cfg.search.mcp_api_key,
        )

    rapporteur = Rapporteur(
        llm,
        report_language=scenario.get("report_language", "zh"),
    )
    workflow = ResearchWorkflow(coordinator, planner, researcher, rapporteur)

    final_state: Dict[str, Any] = {}
    for update in workflow.stream_interactive(
        scenario["query"],
        max_iterations=max_iterations,
        auto_approve=True,
        output_format=output_format,
        trace=trace,
    ):
        for value in update.values():
            if isinstance(value, dict):
                final_state = value

    trace = merge_trace_state(trace, final_state.get("trace"))
    metrics = evaluate_state(final_state, scenario, trace=trace)
    # The judge runs AFTER evaluate_state (its llm_call appends at trace end,
    # never consumed by workflow replay) and reports as its own dimension —
    # deliberately kept out of overall_score.
    metrics.update(_run_judge(final_state, llm, trace))
    threshold_result = apply_thresholds(metrics, scenario, threshold_overrides)
    trace.setdefault("metrics", {}).update(metrics)
    trace.setdefault("metrics", {})["passed"] = threshold_result["passed"]
    finalize_trace(trace, metrics)
    trace_path = save_trace(trace, output_dir, final_state=final_state)

    scenario_dir = Path(output_dir) / "eval_reports"
    scenario_dir.mkdir(parents=True, exist_ok=True)
    report_extension = "html" if output_format == "html" else "json" if output_format == "json" else "md"
    report_path = scenario_dir / f"{scenario['id']}_{trace['run_id']}.{report_extension}"
    if final_state.get("final_report"):
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(final_state["final_report"])

    return {
        "scenario_id": scenario["id"],
        "title": scenario["title"],
        "query": scenario["query"],
        "metrics": metrics,
        "passed": threshold_result["passed"],
        "thresholds": threshold_result["thresholds"],
        "failed_thresholds": threshold_result["failed_thresholds"],
        "trace_path": str(trace_path) if trace_path else None,
        "report_path": str(report_path) if final_state.get("final_report") else None,
        "run_id": trace["run_id"],
    }


def _run_judge(
    final_state: Dict[str, Any],
    llm: BaseLLM,
    trace: Dict[str, Any],
) -> Dict[str, Any]:
    """Run the faithfulness judge, degrading to zero scores on failure."""
    try:
        return run_faithfulness_judge(
            final_state.get("final_report") or "",
            final_state.get("evidence_items") or [],
            llm,
        )
    except Exception as exc:
        trace.setdefault("errors", []).append({"where": "judge", "error": str(exc)})
        return {
            "judged_claim_count": 0,
            "faithfulness_score": 0.0,
            "citation_precision": 0.0,
            "judge_verdicts": [],
        }


def _stable_result_fingerprint(result: Dict[str, Any]) -> Dict[str, Any]:
    """Build a deterministic fingerprint for repeated offline benchmark runs."""
    metrics = result.get("metrics") or {}
    stable_metric_keys = [
        "scenario_id",
        "plan_coverage",
        "section_completeness",
        "citation_id_coverage",
        "citation_validity_rate",
        "invalid_citation_count",
        "evidence_count",
        "citation_count",
        "tool_success_rate",
        "grounded_key_finding_rate",
        "trace_completeness",
        "faithfulness_score",
        "citation_precision",
        "degraded_event_count",
        "retries_total",
        "overall_score",
    ]
    return {
        "scenario_id": result.get("scenario_id"),
        "passed": result.get("passed"),
        "metrics": {key: metrics.get(key) for key in stable_metric_keys},
        "failed_thresholds": result.get("failed_thresholds", []),
    }


def _compare_summaries(current: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, Any]:
    """Compare current benchmark summary against a saved baseline summary."""
    baseline_by_id = {item["scenario_id"]: item for item in baseline.get("results", [])}
    rows = []
    regressions = []
    for item in current.get("results", []):
        scenario_id = item["scenario_id"]
        old = baseline_by_id.get(scenario_id)
        if not old:
            rows.append({"scenario_id": scenario_id, "status": "new"})
            continue
        old_score = old.get("metrics", {}).get("overall_score", 0.0)
        new_score = item.get("metrics", {}).get("overall_score", 0.0)
        delta = round(new_score - old_score, 4)
        row = {
            "scenario_id": scenario_id,
            "baseline_score": old_score,
            "current_score": new_score,
            "delta": delta,
            "regressed": delta < -0.02,
        }
        rows.append(row)
        if row["regressed"]:
            regressions.append(row)
    return {
        "baseline_path": baseline.get("summary_path"),
        "rows": rows,
        "regressions": regressions,
        "passed": not regressions,
    }


def run_evaluation(
    live: bool = False,
    provider: str = "deepseek",
    model: Optional[str] = None,
    scenario_ids: Optional[Iterable[str]] = None,
    max_scenarios: Optional[int] = None,
    live_search: bool = False,
    max_iterations: int = 3,
    output_format: str = "markdown",
    output_dir: str = "./outputs",
    fail_under: Optional[float] = None,
    threshold_overrides: Optional[Dict[str, float]] = None,
    compare_summary_path: Optional[str] = None,
    determinism_repeats: int = 1,
) -> Dict[str, Any]:
    """Run the evaluation suite and persist a JSON summary."""
    selected = _select_scenarios(scenario_ids, max_scenarios)
    results = [
        _run_one_scenario(
            scenario=scenario,
            live=live,
            provider=provider,
            model=model,
            live_search=live_search,
            max_iterations=max_iterations,
            output_format=output_format,
            output_dir=output_dir,
            threshold_overrides=threshold_overrides,
        )
        for scenario in selected
    ]

    determinism = {
        "enabled": determinism_repeats > 1 and not live,
        "repeats": determinism_repeats,
        "passed": True,
        "results": [],
    }
    if determinism["enabled"]:
        for scenario in selected:
            repeated = [
                _stable_result_fingerprint(
                    _run_one_scenario(
                        scenario=scenario,
                        live=live,
                        provider=provider,
                        model=model,
                        live_search=live_search,
                        max_iterations=max_iterations,
                        output_format=output_format,
                        output_dir=output_dir,
                        threshold_overrides=threshold_overrides,
                    )
                )
                for _ in range(determinism_repeats)
            ]
            passed = all(item == repeated[0] for item in repeated[1:])
            determinism["results"].append(
                {
                    "scenario_id": scenario["id"],
                    "passed": passed,
                    "fingerprints": repeated,
                }
            )
            determinism["passed"] = determinism["passed"] and passed

    failed_scenarios = [item for item in results if not item.get("passed")]
    average_score = (
        sum(item["metrics"]["overall_score"] for item in results) / len(results)
        if results else 0.0
    )
    passed = not failed_scenarios and determinism["passed"]
    if fail_under is not None and average_score < fail_under:
        passed = False

    summary = {
        "created_at": datetime.now().isoformat(),
        "mode": "live" if live else "offline",
        "provider": provider if live else "fake",
        "model": model if live else "fake-eval-llm",
        "live_search": live_search,
        "scenario_count": len(results),
        "average_score": average_score,
        "fail_under": fail_under,
        "passed": passed,
        "failed_scenarios": [
            {
                "scenario_id": item["scenario_id"],
                "failed_thresholds": item.get("failed_thresholds", []),
            }
            for item in failed_scenarios
        ],
        "determinism": determinism,
        "results": results,
    }

    if compare_summary_path:
        with open(compare_summary_path, "r", encoding="utf-8") as f:
            baseline = json.load(f)
        comparison = _compare_summaries(summary, baseline)
        summary["comparison"] = comparison
        summary["passed"] = summary["passed"] and comparison["passed"]

    output = Path(output_dir) / "eval_reports"
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / f"eval_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    summary["summary_path"] = str(summary_path)
    return summary
