"""Tests for VeriGraph Phase 2 upgrades: Zero-Key demo, sufficiency context,
honest guardrail ablation, state schema cleanliness, and replayable examples.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import get_type_hints

from rich.console import Console

from SDYJ_Agents.agents.planner import Planner
from SDYJ_Agents.cli.main import main, parse_args
from SDYJ_Agents.demo import run_zero_key_demo
from SDYJ_Agents.evaluation.ablation import run_ablation_benchmark
from SDYJ_Agents.evaluation.scenarios import list_scenarios
from SDYJ_Agents.replay import can_deterministically_replay, run_deterministic_replay
from SDYJ_Agents.utils.tracing import load_trace, summarize_trace_tokens
from SDYJ_Agents.workflow.state import ResearchState


class CapturingLLM:
    def __init__(self, response: str = "YES"):
        self.response = response
        self.prompts: list[str] = []

    def generate(self, prompt: str, **kwargs) -> str:
        self.prompts.append(prompt)
        return self.response


def test_research_state_matches_runtime_fields_without_dead_reducers():
    hints = get_type_hints(ResearchState, include_extras=True)
    for required_field in ("query_type", "auto_approve_plan", "simple_response", "evidence_items"):
        assert required_field in hints
    # Ensure dead Annotated[..., operator.add] metadata is not left on list fields.
    assert not hasattr(hints["research_results"], "__metadata__")
    assert not hasattr(hints["evidence_items"], "__metadata__")


def test_planner_sufficiency_prompt_includes_evidence_summary_and_task_progress():
    llm = CapturingLLM("YES")
    planner = Planner(llm)
    state = {
        "query": "How does citation validation prevent hallucinated references?",
        "research_plan": {
            "research_goal": "Audit citation validation",
            "completion_criteria": "Cover URL dedup and ID stripping",
            "sub_tasks": [
                {"task_id": 1, "status": "completed"},
                {"task_id": 2, "status": "pending"},
            ],
        },
        "research_results": [{"source": "tavily", "query": "citation", "results": []}],
        "evidence_items": [
            {
                "evidence_id": "E1",
                "source": "tavily",
                "title": "Citation Grounding Audit",
                "url": "https://example.org/citation-audit",
                "snippet": "Post-generation validation strips fabricated [E99] references.",
                "relevance_score": 0.95,
            }
        ],
        "iteration_count": 1,
        "max_iterations": 3,
    }

    assert planner.evaluate_context_sufficiency(state) is True
    assert len(llm.prompts) == 1
    sent_prompt = llm.prompts[0]
    assert "[PROMPT_ID: planner_evaluate_context]" in sent_prompt
    assert "Citation Grounding Audit" in sent_prompt
    assert "Subtasks completed / pending: 1 / 1" in sent_prompt
    assert "Deduplicated evidence items: 1" in sent_prompt


def test_zero_key_demo_auto_approve_strips_fabricated_id_and_is_replayable(tmp_path):
    buf = io.StringIO()
    demo_console = Console(file=buf, force_terminal=False, width=120)

    result = run_zero_key_demo(
        auto_approve=True,
        output_dir=str(tmp_path),
        console=demo_console,
    )

    state = result["final_state"]
    metrics = state["report_metrics"]
    assert state["current_step"] == "completed"
    assert state["final_report"]
    assert "## Executive Summary" in state["final_report"]
    assert "E99" in metrics["generation_invalid_citation_ids"]
    assert "[E99]" not in state["final_report"]
    assert metrics["citation_validity_rate"] == 1.0
    assert metrics["invalid_citation_count"] == 0
    assert metrics["evidence_count"] == 5  # 6 raw items with 1 duplicate URL -> 5 deduplicated

    trace = load_trace(result["trace_path"])
    ok, reason = can_deterministically_replay(trace)
    assert ok, reason
    replayed = run_deterministic_replay(trace, output_dir=str(tmp_path))
    assert replayed["final_state"]["final_report"]
    assert replayed["trace"]["mode"] == "replay"


def test_zero_key_demo_interactive_hitl_revision_loop(tmp_path):
    buf = io.StringIO()
    demo_console = Console(file=buf, force_terminal=False, width=120)
    answers = iter(["2", "Prioritize SQLite resume and citation auditing", "1"])

    result = run_zero_key_demo(
        auto_approve=False,
        output_dir=str(tmp_path),
        console=demo_console,
        input_fn=lambda _prompt: next(answers),
    )

    plan = result["final_state"]["research_plan"]
    assert "Prioritize SQLite resume and citation auditing" in plan["research_goal"]
    decisions = [
        evt["name"]
        for evt in result["trace"]["events"]
        if evt.get("event_type") == "decision"
    ]
    assert "plan_rejected" in decisions
    assert "plan_approved" in decisions


def test_six_golden_scenarios_registered():
    ids = [s["id"] for s in list_scenarios()]
    assert len(ids) == 6
    assert "multi_agent_architecture_tradeoffs" in ids
    assert "citation_hallucination_stress" in ids


def test_offline_guardrail_ablation_is_honestly_labeled_and_shows_guardrail_delta(tmp_path):
    save_dir = tmp_path / "saved"
    report = run_ablation_benchmark(
        live=False,
        max_iterations=2,
        output_dir=str(tmp_path),
        save_dir=str(save_dir),
    )

    assert report["benchmark_kind"] == "offline_deterministic_guardrail_benchmark"
    assert "Offline" in report["title"]
    assert "NOT real LLM reasoning" in report["scope_disclaimer"]
    assert report["scenario_count"] == 6
    assert (save_dir / "offline_guardrail_ablation.json").exists()
    assert (save_dir / "offline_guardrail_ablation.md").exists()

    by_id = {v["variant_id"]: v for v in report["variants"]}
    single = by_id["single_pass_unverified"]
    unguarded = by_id["multi_agent_unguarded"]
    full = by_id["verigraph_full"]

    assert full["total_invalid_citations"] == 0
    assert full["avg_citation_validity_rate"] == 1.0
    assert unguarded["total_invalid_citations"] > 0
    assert unguarded["avg_citation_validity_rate"] < 1.0
    assert full["avg_evidence_count"] < unguarded["avg_evidence_count"]
    assert full["avg_overall_score"] > unguarded["avg_overall_score"]
    assert full["avg_overall_score"] > single["avg_overall_score"]
    assert full["avg_tokens"] is None


def test_cli_parses_demo_and_ablation_commands(monkeypatch):
    demo_args = parse_args(["demo", "--auto-approve", "--simulate-revision"])
    assert demo_args.command == "demo"
    assert demo_args.auto_approve is True
    assert demo_args.simulate_revision is True

    ablation_args = parse_args(
        ["benchmark", "ablation", "--max-scenarios", "2", "--save-dir", "evals/results"]
    )
    assert ablation_args.command == "benchmark-ablation"
    assert ablation_args.max_scenarios == 2
    assert ablation_args.save_dir == "evals/results"

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert main(["benchmark", "ablation", "--live", "--provider", "deepseek"]) == 2


def test_summarize_trace_tokens_honest_none_and_real_sum():
    assert summarize_trace_tokens({"llm_calls": [{"usage": None}]}) is None
    assert (
        summarize_trace_tokens(
            {
                "llm_calls": [
                    {"usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200}},
                    {"usage": {"input_tokens": 50, "output_tokens": 25}},
                ]
            }
        )
        == 275
    )


def test_repository_sample_trace_is_deterministically_replayable(tmp_path):
    sample_trace_path = Path("examples/sample_trace.json")
    trace = load_trace(str(sample_trace_path))
    ok, reason = can_deterministically_replay(trace)
    assert ok, reason
    replayed = run_deterministic_replay(trace, output_dir=str(tmp_path))
    assert replayed["final_state"]["final_report"]
    assert replayed["trace"]["mode"] == "replay"
