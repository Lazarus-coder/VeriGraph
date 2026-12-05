"""Zero-Key interactive offline demo for VeriGraph.

Runs the real LangGraph StateGraph (Coordinator -> Planner -> HITL Interrupt ->
Researcher -> Rapporteur + Citation Validation) against deterministic multi-source
fixtures so visitors and reviewers can experience the entire system in 30 seconds
without configuring any LLM or search API keys.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .agents.coordinator import Coordinator
from .agents.planner import Planner
from .agents.rapporteur import Rapporteur
from .agents.researcher import Researcher
from .evaluation.runner import CannedSearchTool
from .llm.base import BaseLLM
from .utils.tracing import (
    InstrumentedLLM,
    create_run_trace,
    finalize_trace,
    merge_trace_state,
    run_dir_for,
    save_trace,
)
from .workflow.graph import ResearchWorkflow, open_sqlite_checkpointer


DEMO_SCENARIO: Dict[str, Any] = {
    "id": "verigraph_architecture_demo",
    "title": "Production Multi-Agent Research Architecture & Verification",
    "query": (
        "Compare LangGraph, AutoGen, and CrewAI for production multi-agent research "
        "workflows focusing on HITL checkpoints, citation grounding, and reproducible evals."
    ),
    "canned_results": {
        "tavily": [
            {
                "title": "LangGraph Overview: Durable Execution and Human-in-the-Loop",
                "url": "https://docs.langchain.com/oss/python/langgraph/overview",
                "snippet": (
                    "LangGraph models agent workflows as stateful graphs with persistent "
                    "checkpoints, explicit interrupt gates for human review, and resume "
                    "semantics across failures."
                ),
                "relevance_score": 0.96,
                "metadata": {"published_date": "2026-04-12"},
            },
            {
                "title": "OpenAI Agents SDK: Tracing and Run Inspection",
                "url": "https://openai.github.io/openai-agents-python/tracing/",
                "snippet": (
                    "Structured tracing captures LLM generations, tool invocations, "
                    "handoffs, and errors as inspectable spans for regression testing."
                ),
                "relevance_score": 0.91,
                "metadata": {"published_date": "2026-03-18"},
            },
            {
                "title": "LangGraph Overview Mirror (Duplicate Source Test)",
                "url": "https://docs.langchain.com/oss/python/langgraph/overview#checkpoints",
                "snippet": (
                    "Duplicate fragment URL pointing to the same LangGraph overview page, "
                    "used to verify URL normalization and deduplication."
                ),
                "relevance_score": 0.55,
                "metadata": {"published_date": "2026-04-12"},
            },
            {
                "title": "Model Context Protocol Architecture Specification",
                "url": "https://modelcontextprotocol.io/docs/learn/architecture",
                "snippet": (
                    "MCP standardizes tool discovery, structured inputs/outputs, and error "
                    "boundaries between agent hosts and external data servers."
                ),
                "relevance_score": 0.89,
                "metadata": {"published_date": "2026-04-05"},
            },
        ],
        "arxiv": [
            {
                "title": "Evaluating Citation Grounding in Retrieval-Augmented Research Agents",
                "url": "https://arxiv.org/abs/2406.11289",
                "snippet": (
                    "Post-generation citation verification and claim-to-evidence auditing "
                    "substantially reduce fabricated references compared to prompt-only synthesis."
                ),
                "relevance_score": 0.93,
                "metadata": {
                    "published": "2025-11-14T00:00:00",
                    "authors": ["J. Lin", "M. Patel"],
                },
            },
            {
                "title": "Human Approval Gates for Cost-Bounded Multi-Agent Planning",
                "url": "https://arxiv.org/abs/2502.04192",
                "snippet": (
                    "Inserting a lightweight human approval gate before broad multi-source "
                    "retrieval lowers wasted tool calls and catches plan drift early."
                ),
                "relevance_score": 0.88,
                "metadata": {
                    "published": "2026-02-09T00:00:00",
                    "authors": ["S. Chen", "R. Gomez"],
                },
            },
        ],
    },
}


class DemoLLM(BaseLLM):
    """Deterministic English LLM for Zero-Key interactive VeriGraph demos.

    Supports dynamic plan revision when the user submits feedback at the HITL
    interrupt gate and injects one deliberate fabricated ID (`[E99]`) in the
    draft summary so visitors can watch post-generation citation validation
    catch and strip it in real time.
    """

    def __init__(self, scenario: Dict[str, Any] = DEMO_SCENARIO):
        super().__init__(api_key="zero-key-demo", model="verigraph-offline-demo")
        self.scenario = scenario
        self.last_usage = None
        self._sufficiency_calls = 0

    def _initial_plan(self) -> str:
        return json.dumps(
            {
                "research_goal": (
                    "Evaluate LangGraph, AutoGen, and CrewAI trade-offs for controllable "
                    "multi-agent research with HITL checkpoints and verified citations."
                ),
                "sub_tasks": [
                    {
                        "task_id": 1,
                        "description": "Audit state machine orchestration, HITL interrupts, and durable resume",
                        "search_queries": ["LangGraph durable checkpoints human in the loop overview"],
                        "sources": ["tavily", "arxiv"],
                        "priority": 1,
                    },
                    {
                        "task_id": 2,
                        "description": "Compare citation grounding, tracing spans, and MCP tool boundaries",
                        "search_queries": ["citation verification tracing MCP architecture agents"],
                        "sources": ["tavily", "arxiv"],
                        "priority": 2,
                    },
                ],
                "completion_criteria": (
                    "Produce an evidence-grounded report covering state control, HITL review, "
                    "citation validation, and trace-level evaluation."
                ),
                "estimated_iterations": 2,
            },
            indent=2,
        )

    def _revised_plan(self, feedback: str) -> str:
        clean_feedback = feedback.strip() or "Focus on failure recovery and citation validation"
        return json.dumps(
            {
                "research_goal": (
                    f"Evaluate production multi-agent research frameworks with added focus: {clean_feedback}"
                ),
                "sub_tasks": [
                    {
                        "task_id": 1,
                        "description": "Audit LangGraph HITL interrupt gates and SQLite checkpoint recovery",
                        "search_queries": ["LangGraph durable checkpoints human in the loop overview"],
                        "sources": ["tavily", "arxiv"],
                        "priority": 1,
                    },
                    {
                        "task_id": 2,
                        "description": f"Deep-dive on user focus: {clean_feedback}",
                        "search_queries": ["citation verification tracing MCP architecture agents"],
                        "sources": ["tavily", "arxiv"],
                        "priority": 2,
                    },
                ],
                "completion_criteria": (
                    f"Address '{clean_feedback}' with verified [E#] citations and reproducible traces."
                ),
                "estimated_iterations": 2,
            },
            indent=2,
        )

    def generate(self, prompt: str, **kwargs) -> str:
        if "[PROMPT_ID: coordinator_classify_query]" in prompt:
            return "RESEARCH"

        if "[PROMPT_ID: planner_create_plan]" in prompt:
            return self._initial_plan()

        if "[PROMPT_ID: planner_modify_plan]" in prompt:
            marker = "User Modifications:"
            feedback = ""
            if marker in prompt:
                after = prompt.split(marker, 1)[1].strip()
                feedback = after.splitlines()[0].strip() if after else ""
            return self._revised_plan(feedback)

        if "[PROMPT_ID: planner_evaluate_context]" in prompt:
            self._sufficiency_calls += 1
            return "NO" if self._sufficiency_calls < 2 else "YES"

        if "[PROMPT_ID: rapporteur_summarize]" in prompt:
            # Deliberately includes fabricated [E99] to demonstrate live
            # post-generation stripping by validate_citations().
            return (
                "Production multi-agent research systems fail less from weak prose than from "
                "uncontrolled planning loops, unverified citations, and opaque crashes [E1][E4]. "
                "Stateful graph runtimes such as LangGraph provide explicit checkpointing and "
                "pre-execution human approval gates that stop expensive retrieval drift before "
                "tools run [E1][E5]. Pairing structured tool tracing with standardized MCP tool "
                "boundaries enables deterministic replay and regression debugging [E2][E3]. "
                "Finally, post-generation citation auditing strips fabricated references (such as "
                "an injected invalid marker [E99]) before the report reaches the user [E4]."
            )

        if "[PROMPT_ID: rapporteur_organize_info]" in prompt:
            return json.dumps(
                {
                    "themes": [
                        {
                            "name": "Stateful Control & Human-in-the-Loop Gates",
                            "key_points": [
                                "Explicit graph checkpoints with pre-execution interrupts let humans revise plans before broad tool calls execute [E1][E5].",
                                "Durable SQLite checkpoints allow interrupted or crashed runs to resume from the last completed super-step [E1].",
                            ],
                        },
                        {
                            "name": "Evidence Normalization & Citation Verification",
                            "key_points": [
                                "URL normalization deduplicates mirror fragments before assigning stable E1..En identifiers [E1][E4].",
                                "Post-generation citation validation strips fabricated IDs so body coverage cannot be inflated [E4].",
                            ],
                        },
                        {
                            "name": "Trace v2 Observability & Tool Boundaries",
                            "key_points": [
                                "Capturing node spans, LLM hashes, and tool payloads supports deterministic offline replay and run diffs [E2].",
                                "Standardized MCP interfaces isolate external tool schemas and error boundaries from agent prompts [E3].",
                            ],
                        },
                    ]
                },
                indent=2,
            )

        if "[PROMPT_ID: rapporteur_synthesized_analysis]" in prompt:
            return (
                "### Architecture Trade-offs\n"
                "Compared with free-form conversational agent loops, an explicit LangGraph state "
                "machine bounds recursion, exposes every routing decision, and makes human "
                "review a first-class interrupt rather than an ad-hoc prompt turn [E1][E5].\n\n"
                "### Anti-Hallucination & Replay Guarantees\n"
                "Normalizing multi-source search outputs (Tavily + arXiv) into deduplicated "
                "evidence records (`E1`..`E5`) enforces a strict contract between retrieval and "
                "synthesis [E4]. Combined with Trace v2 prompt-hash caching and MCP error "
                "boundaries, regressions can be reproduced offline without paying for live API "
                "calls [E2][E3]."
            )

        if "[PROMPT_ID: rapporteur_conclusion]" in prompt:
            return (
                "Teams building research agents for production should prioritize controllable "
                "state transitions, explicit HITL checkpoints, deterministic citation validation, "
                "and replayable traces. These four engineering guardrails turn an unpredictable "
                "multi-agent prototype into an auditable, benchmarkable system."
            )

        if "[PROMPT_ID: rapporteur_generate_html]" in prompt:
            return (
                "<!DOCTYPE html>\n<html lang=\"en\">\n<head><meta charset=\"UTF-8\">"
                "<title>VeriGraph Demo Report</title></head>\n<body>\n"
                "<h1>VeriGraph Demo Report</h1>\n"
                "<p>Evidence-grounded multi-agent research summary [E1][E4][E5].</p>\n"
                "</body>\n</html>"
            )

        return "YES"

    def stream_generate(self, prompt: str, **kwargs) -> Iterator[str]:
        yield self.generate(prompt, **kwargs)


def _render_demo_plan(plan: Dict[str, Any]) -> Panel:
    lines: List[Text] = [
        Text("Research Goal", style="bold cyan"),
        Text(str(plan.get("research_goal", "N/A")), style="white"),
        Text(""),
        Text("Completion Criteria", style="bold cyan"),
        Text(str(plan.get("completion_criteria", "N/A")), style="white"),
        Text(""),
        Text("Planned Subtasks", style="bold cyan"),
    ]
    for task in plan.get("sub_tasks", []):
        sources = ", ".join(task.get("sources", []))
        queries = "; ".join(task.get("search_queries", []))
        lines.append(
            Text(
                f"  {task.get('task_id')}. {task.get('description')}  [sources: {sources}]",
                style="white",
            )
        )
        lines.append(Text(f"     queries: {queries}", style="bright_black"))

    return Panel(
        Group(*lines),
        title="[bold cyan]Planner Output -> Entering HITL Interrupt Gate[/]",
        border_style="cyan",
        box=box.ROUNDED,
        padding=(1, 2),
    )


def _default_demo_hitl_callback(
    console: Console,
    input_fn: Callable[[str], str] = input,
) -> Callable[[Dict[str, Any]], Tuple[bool, Optional[str]]]:
    def _callback(state: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        table = Table.grid(expand=True)
        table.add_column(style="bold yellow", width=4, justify="center")
        table.add_column(style="white", ratio=2)
        table.add_column(style="bright_black", ratio=3)
        table.add_row("1", "Approve plan", "Resume graph and run multi-source retrieval")
        table.add_row("2", "Revise plan", "Send feedback to loop back into Planner")
        table.add_row("3", "Cancel demo", "Exit cleanly and save partial trace")
        console.print(
            Panel(
                table,
                title="[bold yellow]Human-in-the-Loop Gate (interrupt_before=['human_review'])[/]",
                border_style="yellow",
                box=box.ROUNDED,
                padding=(1, 2),
            )
        )
        while True:
            choice = input_fn("Select action [1=Approve / 2=Revise / 3=Cancel] (default 1): ").strip() or "1"
            if choice == "1":
                console.print("[green]HITL[/] Plan approved. Resuming workflow -> Researcher.")
                return True, None
            if choice == "2":
                feedback = input_fn("Revision feedback > ").strip() or "Focus on citation verification and SQLite resume"
                console.print(f"[yellow]HITL[/] Plan rejected with feedback: {feedback!r} -> Looping back to Planner.")
                return False, feedback
            if choice == "3":
                raise KeyboardInterrupt("Demo cancelled by user")
            console.print("[red]Invalid choice.[/] Enter 1, 2, or 3.")

    return _callback


def run_zero_key_demo(
    auto_approve: bool = False,
    simulate_revision: bool = False,
    output_format: str = "markdown",
    output_dir: str = "./outputs",
    max_iterations: int = 2,
    console: Optional[Console] = None,
    input_fn: Callable[[str], str] = input,
) -> Dict[str, Any]:
    """Execute the full Zero-Key VeriGraph demo and return run metadata."""
    out = console or Console()
    scenario = DEMO_SCENARIO

    # Fall back gracefully to auto-approve in non-interactive pipes unless
    # simulate_revision explicitly exercises the HITL loop.
    interactive_tty = sys.stdin.isatty() if input_fn is input else True
    effective_auto_approve = auto_approve or (not interactive_tty and not simulate_revision)

    out.print(
        Panel(
            Group(
                Text("VeriGraph — Zero-Key Interactive Demo", style="bold white"),
                Text(
                    "Running real LangGraph StateGraph + SqliteSaver + Multi-Source Fixtures "
                    "+ Citation Guard (0 API keys required).",
                    style="cyan",
                ),
                Text(f"Query: {scenario['query']}", style="white"),
            ),
            border_style="cyan",
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )

    trace = create_run_trace(
        query=scenario["query"],
        provider="offline-demo",
        model="verigraph-offline-demo",
        mode="demo",
        scenario_id=scenario["id"],
    )
    llm = InstrumentedLLM(DemoLLM(scenario), trace)
    coordinator = Coordinator(llm)
    planner = Planner(llm)
    researcher = Researcher(llm, enable_deduplication=True)
    researcher.tavily = CannedSearchTool("tavily", scenario)
    researcher.arxiv = CannedSearchTool("arxiv", scenario)
    researcher.mcp = None
    rapporteur = Rapporteur(
        llm,
        enable_citation_validation=True,
        enable_heuristic_backfill=True,
        report_language="en",
    )

    checkpointer = None
    try:
        db_path = run_dir_for(output_dir, trace["run_id"]) / "checkpoint.sqlite"
        checkpointer = open_sqlite_checkpointer(db_path)
    except ImportError:
        checkpointer = None

    workflow = ResearchWorkflow(
        coordinator,
        planner,
        researcher,
        rapporteur,
        checkpointer=checkpointer,
    )

    revision_decisions: List[Tuple[bool, Optional[str]]] = [
        (False, "Highlight citation hallucination stripping and durable checkpoint resume"),
        (True, None),
    ]

    def _simulated_hitl(state: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        approved, feedback = revision_decisions.pop(0)
        if approved:
            out.print("[green]HITL[/] Simulated reviewer approved revised plan -> Researcher.")
        else:
            out.print(
                f"[yellow]HITL[/] Simulated reviewer requested revision: {feedback!r} -> Planner."
            )
        return approved, feedback

    if simulate_revision:
        callback = _simulated_hitl
        effective_auto_approve = False
    elif effective_auto_approve:
        callback = None
    else:
        callback = _default_demo_hitl_callback(out, input_fn=input_fn)

    final_state: Dict[str, Any] = {}
    last_plan_sig: Optional[str] = None
    last_iter = 0

    try:
        for update in workflow.stream_interactive(
            scenario["query"],
            max_iterations=max_iterations,
            auto_approve=effective_auto_approve,
            human_approval_callback=callback,
            output_format=output_format,
            trace=trace,
        ):
            for node_name, state in update.items():
                if not isinstance(state, dict):
                    continue
                final_state = state
                step = state.get("current_step")
                if node_name == "coordinator":
                    out.print(
                        f"[bold white]Step 1 [Coordinator][/] query_type=[green]{state.get('query_type')}[/] -> Planner"
                    )
                elif step == "planning" and state.get("research_plan"):
                    sig = json.dumps(state["research_plan"], sort_keys=True)
                    if sig != last_plan_sig:
                        out.print(_render_demo_plan(state["research_plan"]))
                        last_plan_sig = sig
                elif step == "awaiting_approval" and effective_auto_approve:
                    out.print(
                        "[bold white]Step 2 [HITL Gate][/] [green]Auto-approved[/] "
                        "(run without --auto-approve to test interactive approve/revise)"
                    )
                elif step == "researching":
                    iteration = state.get("iteration_count", 0)
                    if iteration != last_iter:
                        task = state.get("current_task") or {}
                        evidence_count = len(state.get("evidence_items") or [])
                        out.print(
                            f"[bold white]Step 3 [Researcher {iteration}/{max_iterations}][/] "
                            f"task #{task.get('task_id')}: {task.get('description')} "
                            f"-> [cyan]{evidence_count} deduplicated evidence items[/]"
                        )
                        last_iter = iteration
                elif node_name == "rapporteur":
                    metrics = state.get("report_metrics") or {}
                    stripped = metrics.get("generation_invalid_citation_ids") or []
                    out.print(
                        "[bold white]Step 4 [Rapporteur + Citation Guard][/] "
                        f"evidence={metrics.get('evidence_count', 0)}, "
                        f"valid_citations={metrics.get('citation_count', 0)}, "
                        f"stripped_fabricated={stripped}, "
                        f"delivered_validity={metrics.get('citation_validity_rate', 1.0):.2%}"
                    )
    finally:
        workflow.close()

    trace = merge_trace_state(trace, final_state.get("trace"))
    finalize_trace(trace, final_state.get("report_metrics"))
    extension = "html" if output_format == "html" else "json" if output_format == "json" else "md"
    trace_path = save_trace(
        trace,
        output_dir,
        final_state=final_state,
        report=final_state.get("final_report"),
        report_extension=extension,
    )

    metrics = final_state.get("report_metrics") or {}
    summary_table = Table(title="VeriGraph Zero-Key Demo Summary", box=box.ROUNDED)
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", justify="right", style="white")
    summary_table.add_row("Run ID", str(trace["run_id"]))
    summary_table.add_row("Nodes executed", str(len(trace.get("nodes", []))))
    summary_table.add_row("LLM calls / Tool calls", f"{len(trace.get('llm_calls', []))} / {len(trace.get('tool_calls', []))}")
    summary_table.add_row("Deduplicated evidence", str(metrics.get("evidence_count", 0)))
    summary_table.add_row("Duplicate URL ratio", f"{metrics.get('duplicate_url_ratio', 0.0):.2%}")
    summary_table.add_row("Fabricated IDs stripped", str(metrics.get("generation_invalid_citation_ids") or []))
    summary_table.add_row("Delivered citation validity", f"{metrics.get('citation_validity_rate', 1.0):.2%}")
    summary_table.add_row("Grounded key-finding rate", f"{metrics.get('grounded_key_finding_rate', 0.0):.2%}")
    out.print(summary_table)

    report_artifact = (trace.get("artifacts") or {}).get("report")
    out.print(f"[green][OK][/] Report saved: {report_artifact}")
    out.print(f"[green][OK][/] Trace bundle: {trace_path}")
    out.print(
        f"[dim]Next -> python main.py inspect-run {trace['run_id']} --timeline  |  "
        f"python main.py replay {trace['run_id']}[/dim]"
    )

    return {
        "run_id": trace["run_id"],
        "trace_path": str(trace_path) if trace_path else None,
        "report_path": report_artifact,
        "final_state": final_state,
        "trace": trace,
    }
