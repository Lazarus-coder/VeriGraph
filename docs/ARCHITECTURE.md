# VeriGraph Architecture & Engineering Trade-offs

> This document explains **why** VeriGraph *(package: `SDYJ_Agents`)* is built the way it is: the LangGraph state-machine trade-offs, context-budgeting strategy across agents, three-layer anti-hallucination citation pipeline, SQLite checkpoint resume mechanics, Trace v2 replay design, and known limitations.

---

## 1. Why LangGraph Instead of Conversational Agent Loops

Deep-research workflows have three operational failure modes that free-form chat loops handle poorly:

1. **Plan drift before tool execution**: Letting an autonomous loop immediately fire 10–20 web searches on an ambiguous query wastes latency and API budget before a user can narrow scope.
2. **Unbounded recursion and opaque routing**: Implicit loop counters make it difficult to tell *why* an agent stopped searching or looped infinitely after a tool failure.
3. **Expensive crash recovery**: If a synthesis call times out after 4 minutes of multi-source retrieval, restarting from scratch throws away already-collected evidence.

VeriGraph models the workflow as an explicit **LangGraph `StateGraph`** ([SDYJ_Agents/workflow/graph.py](../SDYJ_Agents/workflow/graph.py)) with:
- Deterministic conditional edges that log every routing decision to the trace (`record_decision`),
- A native pre-execution human gate (`interrupt_before=["human_review"]`),
- A per-run durable `SqliteSaver` checkpointer (`outputs/runs/<run-id>/checkpoint.sqlite`) that enables resuming any interrupted or crashed super-step via `python main.py resume <run-id>`.

---

## 2. Graph Topology & State Semantics

```mermaid
flowchart TD
    START([START]) --> COORD["coordinator_node"]
    COORD --> C_EDGE{should_continue_to_planner}
    C_EDGE -->|GREETING / INAPPROPRIATE| END_SIMPLE([END])
    C_EDGE -->|RESEARCH| PLAN["planner_node<br/>(create_research_plan / modify_plan)"]
    PLAN --> HITL[["interrupt_before=['human_review']<br/>SqliteSaver checkpoint"]]
    HITL --> REVIEW["human_review_node"]
    REVIEW --> H_EDGE{should_continue_research}
    H_EDGE -->|not plan_approved| PLAN
    H_EDGE -->|plan_approved| RES["researcher_node<br/>(Tavily / arXiv / MCP + URL dedup)"]
    RES --> R_EDGE{should_generate_report}
    R_EDGE -->|pending tasks & context insufficient & iter < max| RES
    R_EDGE -->|sufficient / max_iter / no pending / degraded| RAP["rapporteur_node<br/>(budgeted synthesis + validate_citations)"]
    RAP --> END_DONE([END])
```

### State Schema & `StateGraph(dict)` Trade-off

[SDYJ_Agents/workflow/graph.py](../SDYJ_Agents/workflow/graph.py) compiles `StateGraph(dict)` rather than attaching field-level `Annotated[list, operator.add]` reducers:

- **Why**: Every node currently mutates and returns the complete state dictionary (e.g., `Researcher.execute_task` merges deduplicated `evidence_items` in place, and `WorkflowNodes` updates task statuses inside `research_plan`). Under `StateGraph(dict)`, the entire state acts as a single `last-value` channel.
- **Dead-code pitfall eliminated in v0.6**: Earlier versions annotated `research_results` and `evidence_items` with `Annotated[list, operator.add]` inside `ResearchState` even though `StateGraph(dict)` ignored those reducers — and activating them without converting nodes to return incremental deltas would double-append lists on every super-step. [SDYJ_Agents/workflow/state.py](../SDYJ_Agents/workflow/state.py) now accurately documents this `last-value` contract (`total=False`, plain `List[dict]`, and all runtime keys `query_type`, `auto_approve_plan`, `simple_response`).
- **Operational invariant**: Because `StateGraph(dict)` is a single last-value channel, any `graph.update_state(config, values)` call (such as `_apply_approval` and `resume_interactive`) **must write the full state dictionary**; writing a partial dict would drop all other keys.
- **Recursion bound**: `build_invoke_config()` sets `recursion_limit = max(25, 2 * max_iterations + 10)` so long research budgets do not hit LangGraph's default 25-step limit.

---

## 3. Preventing Context Bloat & Information Loss Across Agents

Passing raw conversational transcripts between four agents causes prompt bloat and silent detail loss. VeriGraph instead enforces narrow, structured handoffs:

| Boundary | Artifact Passed | Why It Prevents Bloat / Drift |
| --- | --- | --- |
| `Coordinator -> Planner` | `query`, `query_type`, runtime limits | Drops chit-chat/unsafe requests before planning |
| `Planner <-> Human Review` | Structured JSON `research_plan` (`sub_tasks`, `sources`, `priority`, `completion_criteria`) | User reviews/edits concrete queries & sources before any search tool runs |
| `Researcher -> Evidence Pool` | Normalized, URL-deduplicated `evidence_items` (`E1..En`) | Collapses mirror URLs (fragment/trailing-slash normalized via `normalize_url`) and attaches `domain`, `published_date`, `relevance_score`, `query` |
| `Researcher -> Planner (sufficiency)` | Grounded evidence summary + task counts | `Planner.evaluate_context_sufficiency()` passes `format_evidence_for_prompt(evidence_items, limit=6, char_budget=1800)` plus `completed_tasks / pending_tasks` instead of guessing from raw batch counts |
| `Evidence Pool -> Rapporteur` | Relevance- & char-budgeted prompt block | `select_evidence_for_prompt()` sorts deterministically (`relevance_score` desc -> `published_date` desc -> insertion order) under explicit `limit` and `char_budget=12000` caps so noisy tails never crowd out top sources |

### Engineering Lesson: Fixing "Blind" Context Sufficiency Evaluation

In earlier revisions, `planner_evaluate_context.md` only gave the LLM `results_count` and `current_iteration / max_iterations` — without showing a single retrieved snippet or subtask status. In v0.6, [SDYJ_Agents/agents/planner.py](../SDYJ_Agents/agents/planner.py) and [SDYJ_Agents/prompts/planner_evaluate_context.md](../SDYJ_Agents/prompts/planner_evaluate_context.md) were upgraded to supply deduplicated evidence previews and completed/pending subtask counts so the routing gate `should_generate_report` makes an evidence-informed decision.

---

## 4. Three-Layer Anti-Hallucination & Citation Integrity Pipeline

Citation grounding is enforced across three independent layers ([SDYJ_Agents/utils/evidence.py](../SDYJ_Agents/utils/evidence.py), [SDYJ_Agents/agents/rapporteur.py](../SDYJ_Agents/agents/rapporteur.py)):

1. **Layer 1 — Deterministic Evidence Budgeting (`select_evidence_for_prompt`)**:
   Raw tool results from Tavily, arXiv, and MCP are canonicalized into `E1..En`. Mirror URLs are merged before numbering so duplicate sources cannot inflate evidence counts or dilute prompt budgets.
2. **Layer 2 — Instructed Inline Citations + Metered Backfill**:
   Synthesis prompts (`rapporteur_summarize`, `rapporteur_organize_info`, `rapporteur_synthesized_analysis`) require inline `[E#]` citations on every factual claim and forbid fabricating IDs. Only bullets left uncited by the model fall back to keyword-overlap backfill (`append_citations`), and `report_metrics` explicitly tracks `llm_cited_bullet_count` vs. `heuristic_citation_fallback_count`.
3. **Layer 3 — Post-Generation Stripping & Non-Gameable Evaluation Metrics**:
   - Before delivery, `validate_citations()` strips every `[E#]` not present in `valid_evidence_ids(evidence_items)` and records `generation_citation_validity_rate` and `generation_invalid_citation_ids`.
   - `extract_body_citations()` explicitly excludes auto-generated reference-list lines (`- [E#] ...` / JSON `"citation"`), preventing citation coverage from being self-fulfilling.
   - Semantic support (whether `[E2]` actually supports the claim citing it) is evaluated separately by the batched LLM-as-judge ([SDYJ_Agents/evaluation/judge.py](../SDYJ_Agents/evaluation/judge.py)) and reported as its own thresholded dimension (`faithfulness_score`, `citation_precision`), intentionally excluded from the deterministic `overall_score` blend.

---

## 5. Fault Tolerance, Durable Checkpoints & Crash Resume

Failures are isolated layer by layer so one transient error degrades output visibly instead of killing a multi-minute run:

| Layer | Implementation | Observability Signal |
| --- | --- | --- |
| Retrieval tools | Per-source error dicts with bounded timeouts (Tavily/MCP 20s, arXiv bounded retries) | `tool_calls[].error`, `tool_success_rate` |
| LLM calls | `InstrumentedLLM` retries transient errors (`429`, timeouts, `5xx`) with exponential backoff ([llm_retry.py](../SDYJ_Agents/utils/llm_retry.py)); auth/4xx fail fast | 1 `llm_calls` record per logical call with `retries` & `attempt_errors` |
| Agents & sections | Planner falls back to a minimal plan; failed sufficiency check defaults to report generation; Rapporteur wraps every section in `_safe_section` (visible placeholder; HTML failure falls back to Markdown) | `state.degraded_events`, `degraded` trace events, `degraded_event_count` |
| Graph nodes | A failing research task is marked `status = "failed"` so `get_next_task()` advances instead of spinning | `degraded_events`, task status in `state.final.json` |
| Process / CLI | Per-run `SqliteSaver` (`checkpoint.sqlite`); `workflow.close()` releases SQLite file locks on Windows; crashes persist `state.partial.json` + merged trace and return exit code `4` | `resume <run-id>`, exit codes: `0` ok, `1` CLI error, `2` missing key, `3` eval gate fail, `4` crash |

### Multi-Provider Token Observability

All four LLM wrappers (`DeepSeekLLM`, `OpenAILLM`, `ClaudeLLM`, `GeminiLLM`) populate a normalized `last_usage` dictionary (`prompt_tokens`, `completion_tokens`, `total_tokens`) on every `generate()` call. `InstrumentedLLM` records this on each `llm_calls` entry, and `summarize_trace_tokens()` aggregates real provider usage (returning `None` in offline fake-LLM runs rather than inventing synthetic token counts).

---

## 6. Trace v2 & Prompt-Hash Deterministic Replay

Every run persists a self-contained bundle under `outputs/runs/<run-id>/` (`trace.json`, `events.jsonl`, `state.final.json` or `state.partial.json`, `checkpoint.sqlite`, `report.*`):

- **Secret redaction**: `safe_snapshot()` redacts any key containing `api_key`, `authorization`, `bearer`, `password`, `secret`, `token`, or `credential`.
- **Prompt-hash replay matching**: Because every prompt template injects a `CURRENT_TIME: ...` header, `replay_prompt_hash()` normalizes that line away before computing SHA-256. [SDYJ_Agents/replay.py](../SDYJ_Agents/replay.py) matches recorded LLM calls by normalized prompt hash first (and tool calls by `(source, query)`), falling back to sequential order only for legacy hash-less traces.
- **Zero-Key Demo & CI Parity**: `python main.py demo` executes this exact production `ResearchWorkflow` + `SqliteSaver` + `InstrumentedLLM` + `validate_citations` stack over deterministic fixtures, producing a trace bundle that immediately passes `python main.py replay`.

---

## 7. Known Limitations & v0.7 Roadmap

Engineering clarity means documenting current boundaries honestly:

1. **Sequential retrieval in `Researcher.execute_task`**: `query × source` searches currently run sequentially ([researcher.py](../SDYJ_Agents/agents/researcher.py)). Parallelizing per-task searches with bounded concurrency (while keeping deterministic evidence ordering) is planned for v0.7.
2. **`Coordinator.classify_query()` executes prior to `graph.stream()`**: `initialize_research()` runs classification before LangGraph enters `coordinator_node`, so call `L1` records `node=None` and sits outside `coordinator_node` latency tracking. Moving classification inside `coordinator_node` will make node-level span attribution exact.
3. **Lightweight HTTP MCP adapter**: [mcp_client.py](../SDYJ_Agents/tools/mcp_client.py) currently speaks a simple REST tool endpoint and calls `asyncio.run()` from synchronous `Researcher._search` (which would raise inside an already-running event loop such as FastAPI/Jupyter). Migrating to the official MCP SDK transports and async graph execution (`astream`) is planned for v0.7.
4. **Monolithic CLI module**: [SDYJ_Agents/cli/main.py](../SDYJ_Agents/cli/main.py) (~1,950 lines) combines argument parsing, Rich rendering, config persistence, and command dispatch. Splitting into `cli/commands/`, `cli/render.py`, and `cli/config_store.py` will improve maintainability.
5. **Post-generation stripping vs. an active Verifier Agent loop**: Citation validation currently strips fabricated IDs deterministically and runs LLM-as-judge during evaluation. Adding a dedicated in-graph Verifier node that triggers targeted claim revision when `faithfulness_score` drops below threshold is a v0.7 target.
6. **Offline vs. live benchmark baselines**: Committed snapshots under `evals/results/` currently cover the 6-scenario **Offline Deterministic Guardrail Benchmark** (verifying engineering guardrails with 0 API keys). Accumulating versioned `--live` multi-model baselines (DeepSeek / OpenAI / Claude / Gemini) is an ongoing benchmark goal.
