"""Reproducible ablation benchmark comparing pipeline configurations.

Supports two modes:
- Offline (default, no API keys): ``Offline Deterministic Guardrail Benchmark``
  running deterministic canned LLM responses (with deliberate fabricated-ID
  and failure injections) against fixed multi-source fixtures to verify URL
  deduplication, post-generation citation validation, fault degradation, and
  trace completeness.
- Live (``--live``): executes the same 3 pipeline configurations against a real
  LLM provider (with canned or live search) so teams can record live reasoning
  and grounding comparisons.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ..agents.coordinator import Coordinator
from ..agents.planner import Planner
from ..agents.rapporteur import Rapporteur
from ..agents.researcher import Researcher
from ..llm.base import BaseLLM
from ..utils.config import load_config_from_env
from ..utils.llm_retry import RetryPolicy
from ..utils.tracing import (
    InstrumentedLLM,
    create_run_trace,
    finalize_trace,
    merge_trace_state,
    record_node_event,
    record_tool_call,
    save_trace,
)
from ..workflow.graph import ResearchWorkflow
from .metrics import evaluate_state
from .runner import (
    CannedSearchTool,
    FakeEvalLLM,
    _create_llm,
    _run_judge,
    _select_scenarios,
)


ABLATION_VARIANTS: List[Dict[str, Any]] = [
    {
        "id": "single_pass_unverified",
        "label": "Single-Pass Baseline (Unverified)",
        "description": (
            "1-shot single-source retrieval without task planning, URL deduplication, "
            "or post-generation citation validation."
        ),
        "mode": "single_pass",
        "enable_deduplication": False,
        "enable_citation_validation": False,
        "enable_heuristic_backfill": False,
    },
    {
        "id": "multi_agent_unguarded",
        "label": "Multi-Agent (No Dedup / No Citation Guard)",
        "description": (
            "Full LangGraph multi-agent workflow with URL deduplication and "
            "post-generation citation validation disabled."
        ),
        "mode": "multi_agent",
        "enable_deduplication": False,
        "enable_citation_validation": False,
        "enable_heuristic_backfill": False,
    },
    {
        "id": "verigraph_full",
        "label": "VeriGraph Full (Dedup + Citation Guard + Retry)",
        "description": (
            "Full LangGraph multi-agent workflow with normalized URL deduplication, "
            "relevance-budgeted evidence, 3-layer citation validation, and fault recovery."
        ),
        "mode": "multi_agent",
        "enable_deduplication": True,
        "enable_citation_validation": True,
        "enable_heuristic_backfill": True,
    },
]


def _create_ablation_llm(
    live: bool,
    provider: str,
    model: Optional[str],
    trace: Dict[str, Any],
    scenario: Dict[str, Any],
    inject_fabricated_citations: bool,
) -> BaseLLM:
    if live:
        return _create_llm(
            live=True,
            provider=provider,
            model=model,
            trace=trace,
            scenario=scenario,
        )
    offline_policy = RetryPolicy(max_retries=2, base_delay=0.0)
    return InstrumentedLLM(
        FakeEvalLLM(
            failures=scenario.get("llm_failures"),
            scenario=scenario,
            inject_fabricated_citations=inject_fabricated_citations,
        ),
        trace,
        retry_policy=offline_policy,
    )


def _run_single_pass_variant(
    scenario: Dict[str, Any],
    variant: Dict[str, Any],
    live: bool,
    provider: str,
    model: Optional[str],
    live_search: bool,
    output_dir: str,
) -> Dict[str, Any]:
    """Execute a minimal single-pass baseline without planning or guardrails."""
    trace = create_run_trace(
        query=scenario["query"],
        provider=provider if live else "fake",
        model=model if live else "fake-eval-llm",
        mode=f"ablation:{variant['id']}",
        scenario_id=scenario["id"],
    )
    llm = _create_ablation_llm(
        live=live,
        provider=provider,
        model=model,
        trace=trace,
        scenario=scenario,
        inject_fabricated_citations=not live,
    )

    started = time.perf_counter()
    if not live_search:
        search_tool = CannedSearchTool("tavily", scenario)
    else:
        env_cfg = load_config_from_env()
        researcher = Researcher(llm=llm, tavily_api_key=env_cfg.search.tavily_api_key)
        search_tool = researcher.tavily or CannedSearchTool("tavily", scenario)

    tool_started = time.perf_counter()
    raw_batch = search_tool.search(scenario["query"])
    tool_ms = int(round((time.perf_counter() - tool_started) * 1000))
    record_tool_call(
        trace,
        source=raw_batch.get("source", "tavily"),
        query=scenario["query"],
        task_id=1,
        latency_ms=tool_ms,
        result_count=len(raw_batch.get("results", [])),
        error=raw_batch.get("error"),
        result=raw_batch,
    )

    # No URL deduplication in the unverified single-pass baseline.
    evidence_items: List[Dict[str, Any]] = []
    for index, item in enumerate(raw_batch.get("results", []) or [], 1):
        evidence_items.append(
            {
                "evidence_id": f"E{index}",
                "task_id": 1,
                "query": scenario["query"],
                "source": raw_batch.get("source", "tavily"),
                "title": item.get("title") or "Untitled",
                "url": item.get("url") or "",
                "snippet": item.get("snippet") or "",
                "relevance_score": item.get("relevance_score"),
            }
        )

    # Single-pass unverified draft: one LLM call, no planning or citation guard.
    if live:
        prompt = (
            f"Write a concise Markdown summary answering the following query using the "
            f"snippets below. Cite evidence as [E#] when helpful.\n\n"
            f"Query: {scenario['query']}\n\n"
            + "\n".join(
                f"- [{item['evidence_id']}] {item['title']}: {item['snippet'][:240]}"
                for item in evidence_items
            )
        )
        body = llm.generate(prompt, temperature=0.5, max_tokens=1200)
    else:
        # Offline deterministic single-pass draft exercises the exact same
        # metrics with missing sections, unverified bullets, and fabricated IDs.
        raw_summary = llm.generate(
            f"[PROMPT_ID: rapporteur_summarize]\n{scenario['query']}"
        )
        body = (
            f"# {scenario['title']}\n\n"
            f"## {'Executive Summary' if scenario.get('report_language') == 'en' else '执行摘要'}\n\n"
            f"{raw_summary}\n\n"
            f"## {'Key Findings' if scenario.get('report_language') == 'en' else '核心发现'}\n\n"
            f"- Single-pass synthesis without structured planning or citation verification [E99].\n"
            f"- Duplicate URLs and source outages are not isolated or normalized.\n"
        )

    elapsed_ms = int(round((time.perf_counter() - started) * 1000))
    record_node_event(trace, "single_pass", elapsed_ms, metadata={"evidence_count": len(evidence_items)})

    final_state: Dict[str, Any] = {
        "query": scenario["query"],
        "research_plan": {},
        "research_results": [raw_batch],
        "evidence_items": evidence_items,
        "iteration_count": 1,
        "final_report": body,
        "degraded_events": [],
        "trace": trace,
        "output_format": "markdown",
    }

    metrics = evaluate_state(final_state, scenario, trace=trace)
    metrics.update(_run_judge(final_state, llm, trace))
    finalize_trace(trace, metrics)
    save_trace(trace, output_dir, final_state=final_state)
    return {
        "scenario_id": scenario["id"],
        "variant_id": variant["id"],
        "run_id": trace["run_id"],
        "metrics": metrics,
    }


def _run_multi_agent_variant(
    scenario: Dict[str, Any],
    variant: Dict[str, Any],
    live: bool,
    provider: str,
    model: Optional[str],
    live_search: bool,
    max_iterations: int,
    output_dir: str,
) -> Dict[str, Any]:
    """Execute the LangGraph multi-agent workflow under one guardrail config."""
    trace = create_run_trace(
        query=scenario["query"],
        provider=provider if live else "fake",
        model=model if live else "fake-eval-llm",
        mode=f"ablation:{variant['id']}",
        scenario_id=scenario["id"],
    )
    llm = _create_ablation_llm(
        live=live,
        provider=provider,
        model=model,
        trace=trace,
        scenario=scenario,
        inject_fabricated_citations=not live,
    )

    coordinator = Coordinator(llm)
    planner = Planner(llm)
    if not live_search:
        researcher = Researcher(
            llm,
            enable_deduplication=variant["enable_deduplication"],
        )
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
            enable_deduplication=variant["enable_deduplication"],
        )

    rapporteur = Rapporteur(
        llm,
        enable_citation_validation=variant["enable_citation_validation"],
        enable_heuristic_backfill=variant["enable_heuristic_backfill"],
        report_language=scenario.get("report_language", "zh"),
    )
    workflow = ResearchWorkflow(coordinator, planner, researcher, rapporteur)

    final_state: Dict[str, Any] = {}
    for update in workflow.stream_interactive(
        scenario["query"],
        max_iterations=max_iterations,
        auto_approve=True,
        output_format="markdown",
        trace=trace,
    ):
        for value in update.values():
            if isinstance(value, dict):
                final_state = value

    trace = merge_trace_state(trace, final_state.get("trace"))
    metrics = evaluate_state(final_state, scenario, trace=trace)
    metrics.update(_run_judge(final_state, llm, trace))
    finalize_trace(trace, metrics)
    save_trace(trace, output_dir, final_state=final_state)
    return {
        "scenario_id": scenario["id"],
        "variant_id": variant["id"],
        "run_id": trace["run_id"],
        "metrics": metrics,
    }


def _avg(values: List[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _aggregate_variant(
    variant: Dict[str, Any],
    runs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    metrics_list = [run["metrics"] for run in runs]
    token_values = [
        int(m["total_tokens"])
        for m in metrics_list
        if isinstance(m.get("total_tokens"), (int, float))
    ]
    return {
        "variant_id": variant["id"],
        "label": variant["label"],
        "description": variant["description"],
        "scenario_count": len(runs),
        "avg_overall_score": _avg([float(m.get("overall_score", 0.0)) for m in metrics_list]),
        "avg_citation_validity_rate": _avg([float(m.get("citation_validity_rate", 0.0)) for m in metrics_list]),
        "total_invalid_citations": sum(int(m.get("invalid_citation_count", 0)) for m in metrics_list),
        "avg_citation_id_coverage": _avg([float(m.get("citation_id_coverage", 0.0)) for m in metrics_list]),
        "avg_grounded_key_finding_rate": _avg([float(m.get("grounded_key_finding_rate", 0.0)) for m in metrics_list]),
        "avg_evidence_count": _avg([float(m.get("evidence_count", 0)) for m in metrics_list]),
        "avg_duplicate_url_ratio": _avg([float(m.get("duplicate_url_ratio", 0.0)) for m in metrics_list]),
        "avg_tool_success_rate": _avg([float(m.get("tool_success_rate", 0.0)) for m in metrics_list]),
        "avg_trace_completeness": _avg([float(m.get("trace_completeness", 0.0)) for m in metrics_list]),
        "avg_faithfulness_score": _avg([float(m.get("faithfulness_score", 0.0)) for m in metrics_list]),
        "avg_latency_ms": _avg([float(m.get("total_latency_ms", 0)) for m in metrics_list]),
        "avg_tokens": _avg([float(v) for v in token_values]) if token_values else None,
        "runs": runs,
    }


def render_ablation_markdown(report: Dict[str, Any]) -> str:
    """Render an ablation report as a self-contained Markdown document."""
    lines = [
        f"# {report['title']}",
        "",
        f"> **Benchmark Kind:** `{report['benchmark_kind']}`  ",
        f"> **Mode:** `{report['mode']}` | **Provider:** `{report['provider']}` | "
        f"**Model:** `{report['model']}` | **Scenarios:** `{report['scenario_count']}`  ",
        f"> **Generated:** `{report['created_at']}`",
        "",
        f"**Scope Note:** {report['scope_disclaimer']}",
        "",
        "## Aggregate Comparison",
        "",
        "| Configuration | Overall Score | Citation Validity | Invalid IDs Surviving | Body Citation Coverage | Grounded Key Findings | Trace Completeness | Avg Evidence Items | Avg Latency (ms) | Avg Tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for item in report["variants"]:
        avg_tokens = (
            f"{item['avg_tokens']:.1f}"
            if isinstance(item.get("avg_tokens"), (int, float))
            else "N/A (offline)"
        )
        lines.append(
            f"| {item['label']} | {item['avg_overall_score']:.4f} | "
            f"{item['avg_citation_validity_rate']:.2%} | {item['total_invalid_citations']} | "
            f"{item['avg_citation_id_coverage']:.2%} | {item['avg_grounded_key_finding_rate']:.2%} | "
            f"{item['avg_trace_completeness']:.2%} | {item['avg_evidence_count']:.2f} | "
            f"{item['avg_latency_ms']:.1f} | {avg_tokens} |"
        )

    lines.extend(
        [
            "",
            "## Per-Scenario Breakdown (`verigraph_full` vs `multi_agent_unguarded`)",
            "",
            "| Scenario | Single-Pass Score | Unguarded Multi-Agent Score (Invalid IDs) | VeriGraph Full Score (Invalid IDs) | Full Evidence Count (Dedup) | Unguarded Evidence Count (No Dedup) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    by_variant = {v["variant_id"]: {r["scenario_id"]: r["metrics"] for r in v["runs"]} for v in report["variants"]}
    for scenario_id in report["scenario_ids"]:
        sp = by_variant.get("single_pass_unverified", {}).get(scenario_id, {})
        ug = by_variant.get("multi_agent_unguarded", {}).get(scenario_id, {})
        vg = by_variant.get("verigraph_full", {}).get(scenario_id, {})
        lines.append(
            f"| `{scenario_id}` | {sp.get('overall_score', 0.0):.4f} | "
            f"{ug.get('overall_score', 0.0):.4f} ({ug.get('invalid_citation_count', 0)}) | "
            f"{vg.get('overall_score', 0.0):.4f} ({vg.get('invalid_citation_count', 0)}) | "
            f"{vg.get('evidence_count', 0)} | {ug.get('evidence_count', 0)} |"
        )

    lines.extend(
        [
            "",
            "## Reproduce",
            "",
            "```bash",
            "# Offline deterministic guardrail benchmark (0 API keys)",
            "python main.py benchmark ablation",
            "",
            "# Live LLM ablation (requires configured provider API key in .env)",
            "python main.py benchmark ablation --live --provider deepseek --model deepseek-v4-flash",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_ablation_benchmark(
    live: bool = False,
    provider: str = "deepseek",
    model: Optional[str] = None,
    scenario_ids: Optional[Iterable[str]] = None,
    max_scenarios: Optional[int] = None,
    live_search: bool = False,
    max_iterations: int = 2,
    output_dir: str = "./outputs",
    save_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all ablation variants across the selected Golden Dataset scenarios."""
    selected = _select_scenarios(scenario_ids, max_scenarios)

    if live:
        benchmark_kind = "live_llm_ablation_benchmark"
        title = f"Live LLM Ablation Benchmark ({provider}/{model or 'default'})"
        scope_disclaimer = (
            "Evaluated using a live LLM provider against deterministic multi-source fixtures "
            "(or live web/arXiv retrieval when --live-search is passed)."
        )
    else:
        benchmark_kind = "offline_deterministic_guardrail_benchmark"
        title = "Offline Deterministic Guardrail Benchmark (Ablation)"
        scope_disclaimer = (
            "Offline mode uses deterministic canned LLM responses (including deliberate fabricated "
            "citation IDs [E99]/[E42] and injected tool/LLM faults) over fixed multi-source fixtures. "
            "It benchmarks engineering guardrails (URL deduplication, citation validation, fault "
            "degradation, trace completeness) — NOT real LLM reasoning quality. Run with --live "
            "to evaluate a real model."
        )

    variant_summaries = []
    for variant in ABLATION_VARIANTS:
        runs = []
        for scenario in selected:
            if variant["mode"] == "single_pass":
                run_result = _run_single_pass_variant(
                    scenario=scenario,
                    variant=variant,
                    live=live,
                    provider=provider,
                    model=model,
                    live_search=live_search,
                    output_dir=output_dir,
                )
            else:
                run_result = _run_multi_agent_variant(
                    scenario=scenario,
                    variant=variant,
                    live=live,
                    provider=provider,
                    model=model,
                    live_search=live_search,
                    max_iterations=max_iterations,
                    output_dir=output_dir,
                )
            runs.append(run_result)
        variant_summaries.append(_aggregate_variant(variant, runs))

    report: Dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "benchmark_kind": benchmark_kind,
        "title": title,
        "scope_disclaimer": scope_disclaimer,
        "mode": "live" if live else "offline",
        "provider": provider if live else "fake",
        "model": model if live else "fake-eval-llm",
        "live_search": live_search,
        "max_iterations": max_iterations,
        "scenario_count": len(selected),
        "scenario_ids": [s["id"] for s in selected],
        "variants": variant_summaries,
    }

    markdown = render_ablation_markdown(report)

    eval_out = Path(output_dir) / "eval_reports"
    eval_out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "live_ablation" if live else "offline_guardrail_ablation"
    json_path = eval_out / f"{prefix}_{stamp}.json"
    md_path = eval_out / f"{prefix}_{stamp}.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    report["json_path"] = json_path.as_posix()
    report["markdown_path"] = md_path.as_posix()

    if save_dir:
        target_dir = Path(save_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        fixed_json = target_dir / f"{prefix}.json"
        fixed_md = target_dir / f"{prefix}.md"
        with open(fixed_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        with open(fixed_md, "w", encoding="utf-8") as f:
            f.write(markdown)
        report["saved_json_path"] = fixed_json.as_posix()
        report["saved_markdown_path"] = fixed_md.as_posix()

    return report
